"""
extract_eta_frames.py — BASILISK → η-frame schema adapter (Phase 3, sub-task A4.3).

Reads BASILISK surface-snapshot output (VOF / facets / heights) and emits a
schema-v1-compliant `.nc` + co-located `manifest.json` via the shared
`eta_frame_io` module.

Pipeline:
  1. Discover BASILISK snapshot files (one per frame).
  2. Parse each frame into a height field on (x, y) → η(x, y).
  3. Re-grid the (x, y) Cartesian field onto the canonical polar (r, θ).
  4. Compute modal amplitudes via Hankel-Fourier projection on (r, θ).
  5. Build a Manifest with material + drive + numerical config + citations.
  6. Write everything via `EtaFrameWriter.write_all`.

This module is a **pure adapter** — it does NOT run BASILISK (that's
`run_faraday.py`'s job) and does NOT contain physics beyond the projection
math. The projection math is documented inline with citations.

Conventions:
  - **BASILISK output formats** we accept (BASILISK supports several; the
    Phase 2 research note specifically calls out `output_facets()` and
    `heights()`). Two input modes are supported:
      mode='heights'  — text/CSV per-frame files with rows of `x y z` where
                        z is the interface height at (x, y). One file per
                        time-step, named `<prefix>_<step>.<ext>`.
      mode='matrix'   — rectangular gridded `output_matrix()` files. Each
                        file is a 2D array of η values on a regular (x, y)
                        grid. Header (if present) is auto-stripped.
      mode='npz'      — direct .npz files containing arrays {x, y, eta, t}
                        per frame, produced by a downstream BASILISK-side
                        Python post-processor. Useful if the BASILISK driver
                        pre-converts.
  - Frame indexing: file names sorted lexicographically by their numeric
    suffix (zero-pad if needed in `run_faraday.py`).
  - **Time stamps**: read from the per-frame snapshot metadata if available;
    otherwise built from `dt_frame_s * frame_index`.
  - **Polar grid**: default n_r=128, n_theta=256 per the schema spec
    §Per-frame surface dump size design point.

Citations carried through (inline):
  - Périnet, Juric & Tuckerman 2009, J. Fluid Mech. 635, 1-26 — BASILISK
    Faraday baseline + anchor for square/hexagonal patterns.
  - Westra, Binks & van de Water 2003, J. Fluid Mech. 496, 1-32 — composite
    drive monochromatic Faraday anchor.
  - Edwards & Fauve 1994, J. Fluid Mech. 278, 123-148 — Faraday damping
    table + composite-drive 12-fold anchor (correction per Phase 2).

Honest simplifications declared (propagated to the manifest):
  - Bilinear interpolation for Cartesian→polar regrid (adequate per Phase 2
    A4 note §6.3; higher-order is future work). Documented.
  - Modal projection truncated at (m_max, n_max) supplied by caller — modes
    beyond truncation are discarded losslessly w.r.t. that truncation but the
    raw η_field is preserved, so projection can be redone at a different
    truncation downstream.
  - The eigenvalues stored alongside `mode_labels` are the **flat-disk
    Bessel zeros** k²_{m,n} = (α_{m,n}/R)² (canonical disk Laplacian
    eigenvalues). For BASILISK runs in curved or periodic-patch geometries
    these are NOT the true eigenvalues of the run's container — they are the
    canonical projection basis. This is a deliberate convention so the
    downstream cipher v13 reading-grid sees the same basis across substrates.

Author: Phase 3 implementation agent, 2026-05-23.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np

# scipy.special is in numpy's standard scipy stack; required for Bessel zeros.
try:
    from scipy.special import jn, jn_zeros
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "extract_eta_frames requires scipy. Install via `pip install scipy`."
    ) from e

# Import the shared writer module — relative path; this script lives in
# scripts/basilisk_driver/, and the writer lives in
# scripts/cymatic_discovery_simulator/.
_HERE = Path(__file__).resolve().parent
_GWC_SCRIPTS = _HERE.parent
sys.path.insert(0, str(_GWC_SCRIPTS / "cymatic_discovery_simulator"))

from eta_frame_io import (  # type: ignore[import]
    Citation,
    EtaFrameWriter,
    Manifest,
    SCHEMA_VERSION,
    detect_git_commit,
)


# =============================================================================
# Configuration dataclasses
# =============================================================================


@dataclass
class BasiliskRunConfig:
    """User-supplied configuration for the extractor (one run = one .nc)."""

    # Where BASILISK dumped its surface snapshots.
    input_dir: Path
    input_mode: str = "heights"  # 'heights' | 'matrix' | 'npz'
    file_glob: str = "snapshot_*"
    """Glob pattern for snapshot files (zero-padded numeric suffix preferred)."""

    # Output target.
    output_path: Path = Path("eta_frames.nc")

    # Polar regridding target.
    n_r: int = 128
    n_theta: int = 256

    # Modal truncation.
    m_max: int = 7
    n_max: int = 7

    # Geometry — required for the regrid to know R.
    R_m: float = 0.05
    h_m: float = 0.01

    # Material.
    rho_kg_m3: float = 998.0
    sigma_N_m: float = 0.0728
    mu_Pa_s: float = 1.0e-3
    material_preset: str = "water"

    # Drive (single- or two-frequency Faraday).
    drive_type: str = "single_freq"
    drive_f_hz: Optional[float] = None
    drive_f1_hz: Optional[float] = None
    drive_f2_hz: Optional[float] = None
    drive_amp_m_s2: Optional[float] = None
    drive_amp1_m_s2: Optional[float] = None
    drive_amp2_m_s2: Optional[float] = None

    # Time-stamp handling.
    dt_frame_s: Optional[float] = None
    """If snapshot files don't carry timestamps, frames are placed at
    k * dt_frame_s."""

    # Numerical-method tags.
    damping_model: str = "full_ns"  # BASILISK is full NS
    nonlinear_model: str = "full_ns"
    geometry_model: str = "flat"  # BASILISK Cartesian patch; we project to disk
    time_integrator: str = "basilisk_projection_method"

    # Validation case (if reproducing a published anchor).
    validation_case: Optional[str] = None
    expected_value: Optional[float] = None
    verdict: Optional[str] = None

    # Audit fields.
    platform: Optional[str] = None
    run_id: Optional[str] = None
    extra_simplifications: list[str] = field(default_factory=list)
    extra_citations: list[Citation] = field(default_factory=list)


# =============================================================================
# Snapshot discovery + parsing
# =============================================================================


_NUM_RE = re.compile(r"(\d+)")


def _numeric_sort_key(p: Path) -> tuple:
    """Sort by trailing integer in the file stem so 'snapshot_10' follows
    'snapshot_9'."""
    matches = _NUM_RE.findall(p.stem)
    if matches:
        return (int(matches[-1]), p.name)
    return (10**18, p.name)


def discover_snapshots(input_dir: Path, file_glob: str) -> list[Path]:
    files = sorted(input_dir.glob(file_glob), key=_numeric_sort_key)
    if not files:
        raise FileNotFoundError(
            f"No BASILISK snapshots matching {file_glob!r} found in {input_dir}"
        )
    return files


@dataclass
class _RawFrame:
    """Cartesian-grid representation of one snapshot before polar regrid."""
    x: np.ndarray            # 1D grid coords (m), shape (Nx,)
    y: np.ndarray            # 1D grid coords (m), shape (Ny,)
    eta_xy: np.ndarray       # (Nx, Ny) η values (m), measured relative to
                             # the undisturbed free surface
    t: Optional[float] = None
    drive_g: Optional[float] = None


def _parse_heights_file(path: Path) -> _RawFrame:
    """
    Parse a BASILISK 'heights' text/CSV: rows of `x y z` where z is the
    interface elevation.

    Best-effort: handles whitespace OR comma separators, and ignores '#'
    comments. Optionally extracts `t=<float>` from the first comment line
    if present (BASILISK's `output_facets` doesn't natively do this but
    `run_faraday.py` is expected to add it).
    """
    t = None
    drive_g = None
    rows: list[tuple[float, float, float]] = []
    with open(path, "r") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                # Try to read metadata.
                m_t = re.search(r"\bt\s*=\s*([-\d.eE+]+)", s)
                if m_t:
                    try:
                        t = float(m_t.group(1))
                    except ValueError:
                        pass
                m_g = re.search(r"\b(?:drive_g|g)\s*=\s*([-\d.eE+]+)", s)
                if m_g:
                    try:
                        drive_g = float(m_g.group(1))
                    except ValueError:
                        pass
                continue
            # CSV or whitespace.
            if "," in s:
                parts = [p.strip() for p in s.split(",")]
            else:
                parts = s.split()
            if len(parts) < 3:
                continue
            try:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                continue
            rows.append((x, y, z))
    if not rows:
        # Empty frame (typical for t=0 when the BASILISK interface is initially
        # flat — VOF reconstruction extracts zero facets from a flat sheet).
        # Return a degenerate single-cell zero-eta field; downstream re-grid
        # logic will produce a flat polar field. This preserves the t=0 frame
        # in the time series rather than failing the entire extraction.
        return _RawFrame(
            x=np.array([0.0], dtype=np.float64),
            y=np.array([0.0], dtype=np.float64),
            eta_xy=np.zeros((1, 1), dtype=np.float64),
            t=t,
            drive_g=drive_g,
        )

    arr = np.array(rows, dtype=np.float64)
    xs = np.unique(arr[:, 0])
    ys = np.unique(arr[:, 1])
    if len(xs) * len(ys) != len(arr):
        # Scattered (not a perfect rectilinear grid) — bin onto a regular grid
        # by averaging duplicates and using NaN where missing. This lets us
        # accept BASILISK's irregular AMR `output_facets` output.
        eta_xy = _bin_scattered_to_grid(arr[:, 0], arr[:, 1], arr[:, 2], xs, ys)
    else:
        # Perfect grid: index into a (Nx, Ny) array.
        eta_xy = np.full((len(xs), len(ys)), np.nan, dtype=np.float64)
        x_idx = np.searchsorted(xs, arr[:, 0])
        y_idx = np.searchsorted(ys, arr[:, 1])
        eta_xy[x_idx, y_idx] = arr[:, 2]
    return _RawFrame(x=xs, y=ys, eta_xy=eta_xy, t=t, drive_g=drive_g)


def _bin_scattered_to_grid(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    xs: np.ndarray, ys: np.ndarray,
) -> np.ndarray:
    """Coarse bin scattered (x, y, z) onto a regular grid by averaging."""
    eta = np.zeros((len(xs), len(ys)), dtype=np.float64)
    cnt = np.zeros((len(xs), len(ys)), dtype=np.int64)
    x_idx = np.searchsorted(xs, x)
    y_idx = np.searchsorted(ys, y)
    # Clamp to valid range.
    x_idx = np.clip(x_idx, 0, len(xs) - 1)
    y_idx = np.clip(y_idx, 0, len(ys) - 1)
    for i, j, zi in zip(x_idx, y_idx, z):
        eta[i, j] += zi
        cnt[i, j] += 1
    mask = cnt > 0
    eta[mask] /= cnt[mask]
    eta[~mask] = np.nan
    return eta


def _parse_matrix_file(path: Path) -> _RawFrame:
    """
    Parse a BASILISK `output_matrix()` file: typically a header line with
    grid info then a flat array. We try a couple of conventions.

    Convention A (BASILISK default): first line `nx ny xmin xmax ymin ymax`,
    then nx*ny values row-major.
    Convention B: pure numpy-text load (no header) — caller supplies grid
    via separate sidecar.

    Optional comment lines starting with '#' may carry `t=<float>`.
    """
    t = None
    drive_g = None
    nx = ny = None
    xmin = xmax = ymin = ymax = None
    data_lines: list[str] = []
    with open(path, "r") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                m_t = re.search(r"\bt\s*=\s*([-\d.eE+]+)", s)
                if m_t:
                    try:
                        t = float(m_t.group(1))
                    except ValueError:
                        pass
                m_g = re.search(r"\b(?:drive_g|g)\s*=\s*([-\d.eE+]+)", s)
                if m_g:
                    try:
                        drive_g = float(m_g.group(1))
                    except ValueError:
                        pass
                continue
            data_lines.append(s)

    if not data_lines:
        raise ValueError(f"{path}: no data lines")

    # Try convention A.
    first_tokens = data_lines[0].split()
    if len(first_tokens) == 6:
        try:
            nx = int(first_tokens[0])
            ny = int(first_tokens[1])
            xmin = float(first_tokens[2])
            xmax = float(first_tokens[3])
            ymin = float(first_tokens[4])
            ymax = float(first_tokens[5])
            payload = " ".join(data_lines[1:])
            vals = np.fromstring(payload, sep=" ")
            if vals.size == nx * ny:
                eta_xy = vals.reshape(nx, ny)
                xs = np.linspace(xmin, xmax, nx)
                ys = np.linspace(ymin, ymax, ny)
                return _RawFrame(x=xs, y=ys, eta_xy=eta_xy, t=t, drive_g=drive_g)
        except (ValueError, IndexError):
            pass

    # Convention B: pure numpy 2D text. Use loadtxt-style parsing.
    payload = "\n".join(data_lines)
    arr2d = np.loadtxt(payload.splitlines())
    if arr2d.ndim != 2:
        raise ValueError(f"{path}: parsed array is not 2D")
    nx, ny = arr2d.shape
    # No grid info → assume normalized [-1, 1] x [-1, 1] (caller can override).
    xs = np.linspace(-1.0, 1.0, nx)
    ys = np.linspace(-1.0, 1.0, ny)
    return _RawFrame(x=xs, y=ys, eta_xy=arr2d, t=t, drive_g=drive_g)


def _parse_npz_file(path: Path) -> _RawFrame:
    """Pre-converted numpy archive. Expected keys: x, y, eta. Optional: t, g."""
    z = np.load(path)
    x = np.asarray(z["x"], dtype=np.float64)
    y = np.asarray(z["y"], dtype=np.float64)
    eta_xy = np.asarray(z["eta"], dtype=np.float64)
    if eta_xy.shape != (x.size, y.size):
        raise ValueError(
            f"{path}: eta shape {eta_xy.shape} mismatches "
            f"(x={x.size}, y={y.size})"
        )
    t = float(z["t"]) if "t" in z.files else None
    g = float(z["g"]) if "g" in z.files else None
    return _RawFrame(x=x, y=y, eta_xy=eta_xy, t=t, drive_g=g)


_PARSERS = {
    "heights": _parse_heights_file,
    "matrix": _parse_matrix_file,
    "npz": _parse_npz_file,
}


# =============================================================================
# Cartesian → polar regrid
# =============================================================================


def cartesian_to_polar(
    eta_xy: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    R_m: float,
    n_r: int,
    n_theta: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bilinear-interpolate η(x, y) onto a polar grid (r, θ).

    Returns (eta_rt, r, theta) where
        r in [0, R_m] (n_r points),
        theta in [0, 2π) (n_theta points).

    Simplification (documented in manifest):
      - Bilinear is adequate at the modal-reading precision the v13 grid
        needs (see Phase 2 A4 §6.3). Higher-order regrids are future work.
      - Points outside the underlying (x, y) bounding box become NaN; we
        then fill NaNs by replacing with 0 (the undisturbed-surface value).
        That is honest only if the BASILISK domain encloses the disk;
        run_faraday.py is responsible for arranging this.
    """
    r = np.linspace(0.0, R_m, n_r)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)

    # Build the destination (x, y) sample locations.
    rr, tt = np.meshgrid(r, theta, indexing="ij")  # (n_r, n_theta)
    xs_dst = rr * np.cos(tt)
    ys_dst = rr * np.sin(tt)

    # Locate them in the source grid via fractional indices.
    # x[ix] <= xs_dst < x[ix+1]
    nx = len(x)
    ny = len(y)
    dx = (x[-1] - x[0]) / max(nx - 1, 1)
    dy = (y[-1] - y[0]) / max(ny - 1, 1)
    ix_f = (xs_dst - x[0]) / dx
    iy_f = (ys_dst - y[0]) / dy

    # Clamp and split into integer + fractional parts.
    ix0 = np.clip(np.floor(ix_f).astype(np.int64), 0, nx - 2)
    iy0 = np.clip(np.floor(iy_f).astype(np.int64), 0, ny - 2)
    fx = np.clip(ix_f - ix0, 0.0, 1.0)
    fy = np.clip(iy_f - iy0, 0.0, 1.0)

    # Out-of-bounds mask.
    oob = (
        (ix_f < 0) | (ix_f > nx - 1) | (iy_f < 0) | (iy_f > ny - 1)
    )

    # Bilinear weights.
    # NaN-tolerant: replace source NaNs with 0 (undisturbed surface).
    src = np.where(np.isnan(eta_xy), 0.0, eta_xy)
    v00 = src[ix0, iy0]
    v10 = src[ix0 + 1, iy0]
    v01 = src[ix0, iy0 + 1]
    v11 = src[ix0 + 1, iy0 + 1]

    eta_rt = (
        v00 * (1 - fx) * (1 - fy)
        + v10 * fx * (1 - fy)
        + v01 * (1 - fx) * fy
        + v11 * fx * fy
    )
    eta_rt[oob] = 0.0
    return eta_rt, r, theta


# =============================================================================
# Hankel-Fourier modal projection
# =============================================================================


@dataclass
class _ModalBasis:
    """Precomputed modal basis for the canonical disk Laplacian. Reused
    across all frames in a run."""
    labels: np.ndarray            # (n_modes, 2) int
    eigenvalues: np.ndarray       # (n_modes,) float — k²_{m,n}
    # Projection cache: phi[mode, r_idx, theta_idx] (real-valued separable).
    phi: np.ndarray
    # Polar-area-element r dr dθ on the (r, θ) grid for inner-product weights.
    weights: np.ndarray  # (n_r, n_theta)


def build_disk_modal_basis(
    m_max: int,
    n_max: int,
    R_m: float,
    r: np.ndarray,
    theta: np.ndarray,
) -> _ModalBasis:
    """
    Build the canonical Bessel-Fourier basis on a disk of radius R:

        φ_{m, n}(r, θ) = J_m(α_{m, n} · r/R) · exp(i m θ)

    where α_{m, n} is the n-th positive zero of J_m (Neumann-free choice
    here is `jn_zeros` which gives roots of J_m; we use these as the
    canonical projection basis even when the physical BC may differ — see
    docstring at top of file).

    Mode index linearization: outer over m in [0, m_max], inner over
    n in [1, n_max]. Total modes = (m_max + 1) * n_max.

    Returns a _ModalBasis with complex-valued φ. Complex form makes the
    angular FT one step.
    """
    n_modes = (m_max + 1) * n_max
    labels = np.zeros((n_modes, 2), dtype=np.int32)
    eigenvalues = np.zeros((n_modes,), dtype=np.float64)
    phi = np.zeros((n_modes, len(r), len(theta)), dtype=np.complex128)

    for m in range(m_max + 1):
        alphas = jn_zeros(m, n_max)  # array of length n_max
        for n_idx in range(n_max):
            n = n_idx + 1  # 1-indexed radial number per spec convention
            mode_lin = m * n_max + n_idx
            alpha_mn = alphas[n_idx]
            labels[mode_lin] = (m, n)
            eigenvalues[mode_lin] = (alpha_mn / R_m) ** 2
            # Radial part: J_m(α_{m,n} · r/R). Built as a column vector then
            # broadcast against angular factor.
            J_rad = jn(m, alpha_mn * r / R_m)
            ang = np.exp(1j * m * theta)
            phi[mode_lin] = J_rad[:, None] * ang[None, :]

    # Polar area element: dA = r dr dθ. Use trapezoidal weights for r.
    dr = np.gradient(r)
    dtheta = (theta[1] - theta[0]) if len(theta) > 1 else 1.0
    w_r = r * dr  # shape (n_r,)
    weights = w_r[:, None] * dtheta * np.ones_like(theta)[None, :]

    return _ModalBasis(
        labels=labels,
        eigenvalues=eigenvalues,
        phi=phi,
        weights=weights,
    )


def project_to_modes(
    eta_rt: np.ndarray,
    basis: _ModalBasis,
) -> np.ndarray:
    """
    Compute A_{m,n}(t) = ∫∫ η(r,θ) · conj(φ_{m,n}(r,θ)) · r dr dθ / N_{m,n}

    Returns a 1D complex array of length n_modes.

    Honest note: we use the raw inner product (no normalization by the
    Bessel norm), because (a) the v13 reading-grid normalizes downstream
    and (b) the unnormalized amplitudes preserve the relative scaling
    that's directly comparable to η's units (m³ on a disk). The schema
    stores raw amplitudes; consumers normalize as they need.
    """
    weighted = eta_rt[None, :, :] * basis.weights[None, :, :]  # (n_modes, n_r, n_theta) after broadcasting trick:
    # The naive einsum below is cleaner but more memory; use it for clarity.
    return np.einsum(
        "rt,mrt->m", eta_rt * basis.weights, np.conj(basis.phi)
    )


# =============================================================================
# Main extraction routine
# =============================================================================


def extract(cfg: BasiliskRunConfig) -> Path:
    """
    Read BASILISK snapshots from `cfg.input_dir`, regrid + project, and
    write the schema-v1 NetCDF + manifest sidecar to `cfg.output_path`.

    Returns the path to the written `.nc` file.
    """
    if cfg.input_mode not in _PARSERS:
        raise ValueError(
            f"input_mode={cfg.input_mode!r} not in {list(_PARSERS)}"
        )
    parser = _PARSERS[cfg.input_mode]

    snapshots = discover_snapshots(Path(cfg.input_dir), cfg.file_glob)
    n_time = len(snapshots)

    # Build the modal basis once.
    # We need r and theta to build it, which depend on n_r / n_theta / R_m.
    r_grid = np.linspace(0.0, cfg.R_m, cfg.n_r)
    theta_grid = np.linspace(0.0, 2.0 * np.pi, cfg.n_theta, endpoint=False)
    basis = build_disk_modal_basis(
        m_max=cfg.m_max,
        n_max=cfg.n_max,
        R_m=cfg.R_m,
        r=r_grid,
        theta=theta_grid,
    )
    n_modes = basis.labels.shape[0]

    # Allocate output buffers.
    t_arr = np.zeros((n_time,), dtype=np.float64)
    eta_field = np.zeros((n_time, cfg.n_r, cfg.n_theta), dtype=np.float32)
    modal_amps = np.zeros((n_time, n_modes), dtype=np.complex128)
    drive_signal = np.zeros((n_time,), dtype=np.float64)

    t_start = time.time()
    last_t = 0.0
    for k, snap_path in enumerate(snapshots):
        raw = parser(snap_path)
        eta_rt, _r, _th = cartesian_to_polar(
            raw.eta_xy, raw.x, raw.y, cfg.R_m, cfg.n_r, cfg.n_theta
        )
        eta_field[k] = eta_rt.astype(np.float32)
        modal_amps[k] = project_to_modes(eta_rt, basis)

        # Time stamp.
        if raw.t is not None:
            t_arr[k] = raw.t
            last_t = raw.t
        elif cfg.dt_frame_s is not None:
            t_arr[k] = k * cfg.dt_frame_s
            last_t = t_arr[k]
        else:
            t_arr[k] = float(k)  # last-ditch: frame index as time
            last_t = t_arr[k]

        # Drive signal.
        if raw.drive_g is not None:
            drive_signal[k] = raw.drive_g
        else:
            # Reconstruct from cfg if single-freq + amp + f given.
            if (
                cfg.drive_type == "single_freq"
                and cfg.drive_amp_m_s2 is not None
                and cfg.drive_f_hz is not None
            ):
                drive_signal[k] = cfg.drive_amp_m_s2 * np.cos(
                    2 * np.pi * cfg.drive_f_hz * t_arr[k]
                )
            else:
                drive_signal[k] = np.nan

    elapsed = time.time() - t_start

    # ---- Build the manifest. ----
    try:
        _repo_root = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE
        git_commit = detect_git_commit(_repo_root)
    except Exception:
        git_commit = "unknown"
    citations: list[Citation] = [
        Citation(
            id="perinet_juric_tuckerman_2009",
            doi="10.1017/S0022112009007551",
            used_for="BASILISK Faraday baseline; square/hexagonal pattern anchor.",
            eq_or_table="Fig. 2 + Table 1",
        ),
        Citation(
            id="westra_binks_vandewater_2003",
            doi="10.1017/S0022112003006153",
            used_for="Monochromatic Faraday threshold + amplitude scaling (Fig. 9).",
            eq_or_table="Fig. 9",
        ),
        Citation(
            id="edwards_fauve_1994",
            doi="10.1017/S0022112094003642",
            used_for="Composite-drive 12-fold quasipattern; damping Table 1.",
            eq_or_table="Table 1",
        ),
    ] + list(cfg.extra_citations)

    simplifications = [
        "Bilinear interpolation for Cartesian→polar regrid; "
        "higher-order schemes deferred (see Phase 2 A4 §6.3).",
        "Modal projection basis = canonical disk Bessel-Fourier "
        "{J_m(α_{m,n} r/R) exp(i m θ)}; "
        "eigenvalues stored are k²_{m,n} = (α_{m,n}/R)² regardless of the "
        "BASILISK run's actual container BC — deliberate convention so all "
        "substrates share one projection basis for the cipher v13 grid.",
        "Out-of-bounds polar samples filled with zero (undisturbed surface) "
        "— honest only if the BASILISK domain encloses the disk; the "
        "driver must arrange this.",
        f"Modal truncation: m_max={cfg.m_max}, n_max={cfg.n_max}; "
        "raw eta_field is preserved so projection can be redone downstream.",
    ] + list(cfg.extra_simplifications)

    manifest = Manifest.now(
        substrate="basilisk_full_ns",
        git_commit=git_commit,
        run_id=cfg.run_id,
        config={
            "material": {
                "rho": cfg.rho_kg_m3,
                "sigma": cfg.sigma_N_m,
                "mu": cfg.mu_Pa_s,
                "preset": cfg.material_preset,
            },
            "geometry": {
                "R": cfg.R_m,
                "h": cfg.h_m,
            },
            "drive": {
                "type": cfg.drive_type,
                "f_hz": cfg.drive_f_hz,
                "f1_hz": cfg.drive_f1_hz,
                "f2_hz": cfg.drive_f2_hz,
                "amp": cfg.drive_amp_m_s2,
                "amp1": cfg.drive_amp1_m_s2,
                "amp2": cfg.drive_amp2_m_s2,
            },
            "numerical": {
                "damping_model": cfg.damping_model,
                "nonlinear_model": cfg.nonlinear_model,
                "geometry_model": cfg.geometry_model,
                "m_max": cfg.m_max,
                "n_max": cfg.n_max,
                "n_radial": cfg.n_r,
                "n_theta": cfg.n_theta,
                "time_integrator": cfg.time_integrator,
                "input_mode": cfg.input_mode,
                "n_frames": n_time,
            },
        },
        simplifications_declared=simplifications,
        citations=citations,
        validation_case=cfg.validation_case,
        elapsed_s=elapsed,
        platform=cfg.platform,
        solver_module="scripts.basilisk_driver.extract_eta_frames:1.0",
    )

    # ---- Write via the shared writer. ----
    EtaFrameWriter.write_all(
        cfg.output_path,
        manifest,
        geometry="disk",
        t=t_arr,
        eta_field=eta_field,
        modal_amplitudes=modal_amps,
        mode_labels=basis.labels,
        eigenvalues=basis.eigenvalues,
        drive_signal=drive_signal,
        r=r_grid,
        theta=theta_grid,
        # Metadata kwargs forwarded to set_metadata.
        material_rho=cfg.rho_kg_m3,
        material_sigma=cfg.sigma_N_m,
        material_mu=cfg.mu_Pa_s,
        material_preset_name=cfg.material_preset,
        geom_R=cfg.R_m,
        geom_h=cfg.h_m,
        drive_type=cfg.drive_type,
        drive_f_hz=cfg.drive_f_hz,
        drive_f1_hz=cfg.drive_f1_hz,
        drive_f2_hz=cfg.drive_f2_hz,
        drive_amp=cfg.drive_amp_m_s2,
        drive_amp1=cfg.drive_amp1_m_s2,
        drive_amp2=cfg.drive_amp2_m_s2,
        damping_model=cfg.damping_model,
        nonlinear_model=cfg.nonlinear_model,
        geometry_model=cfg.geometry_model,
        m_max=cfg.m_max,
        n_max=cfg.n_max,
        n_radial=cfg.n_r,
        time_integrator=cfg.time_integrator,
        validation_case=cfg.validation_case,
        expected_value=cfg.expected_value,
        verdict=cfg.verdict,
        solver_module="scripts.basilisk_driver.extract_eta_frames:1.0",
    )
    return Path(cfg.output_path)


# =============================================================================
# CLI
# =============================================================================


def _cli(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert BASILISK surface snapshots to η-frame schema v1."
    )
    ap.add_argument("input_dir", type=Path, help="Directory containing BASILISK snapshot files")
    ap.add_argument("output_path", type=Path, help="Output .nc path (manifest.json is co-located)")
    ap.add_argument("--input-mode", choices=list(_PARSERS), default="heights")
    ap.add_argument("--file-glob", default="snapshot_*")
    ap.add_argument("--n-r", type=int, default=128)
    ap.add_argument("--n-theta", type=int, default=256)
    ap.add_argument("--m-max", type=int, default=7)
    ap.add_argument("--n-max", type=int, default=7)
    ap.add_argument("--R", type=float, default=0.05, help="Disk radius (m)")
    ap.add_argument("--h", type=float, default=0.01, help="Depth (m)")
    ap.add_argument("--rho", type=float, default=998.0)
    ap.add_argument("--sigma", type=float, default=0.0728)
    ap.add_argument("--mu", type=float, default=1e-3)
    ap.add_argument("--preset", default="water")
    ap.add_argument("--drive-type", default="single_freq")
    ap.add_argument("--drive-f-hz", type=float, default=None)
    ap.add_argument("--drive-amp", type=float, default=None)
    ap.add_argument("--dt-frame-s", type=float, default=None)
    ap.add_argument("--validation-case", default=None)
    args = ap.parse_args(argv)

    cfg = BasiliskRunConfig(
        input_dir=args.input_dir,
        input_mode=args.input_mode,
        file_glob=args.file_glob,
        output_path=args.output_path,
        n_r=args.n_r,
        n_theta=args.n_theta,
        m_max=args.m_max,
        n_max=args.n_max,
        R_m=args.R,
        h_m=args.h,
        rho_kg_m3=args.rho,
        sigma_N_m=args.sigma,
        mu_Pa_s=args.mu,
        material_preset=args.preset,
        drive_type=args.drive_type,
        drive_f_hz=args.drive_f_hz,
        drive_amp_m_s2=args.drive_amp,
        dt_frame_s=args.dt_frame_s,
        validation_case=args.validation_case,
    )
    out = extract(cfg)
    print(f"Wrote {out}")
    print(f"Manifest: {out.with_name('manifest.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
