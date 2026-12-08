#!/usr/bin/env python3
"""
reprojected_modal_observables.py — Phase 3c modal-time-series recovery.

Motivation (2026-05-29, audit F3 closure):
  The BASILISK production sweep stored `eta_field(t, r, theta)` as a full
  surface-displacement time series (81 frames over 2.0 s) BUT the modal
  Bessel-Fourier projection `modal_amplitudes_{real,imag}(t, modes)`
  was degenerate over its time axis on the sweep we audited (effectively
  all-zero except the final frame; frame 0 NaN from the empty-facet seed).
  Consequently `compare_eta_to_cipher_v2_pump_projected.py` could not
  measure O_C (F120 phase-rocking) from the stored modal amplitudes and
  reported INDETERMINATE for every condition.

  This script re-projects `eta_field(t)` onto the canonical disk
  Bessel-Fourier basis FRAME-BY-FRAME using the SAME projection convention
  as `extract_eta_frames.py` (build_disk_modal_basis + project_to_modes;
  raw inner-product, no Bessel-norm normalization, polar area-element
  weighting w_r = r * dr broadcast against dtheta).

  We then compute O_C on the DOMINANT STRUCTURAL (m > 0) mode using the
  SAME threshold logic as compare_eta_to_cipher_v2_pump_projected.py's
  observable_C_f120_rocking (phase var > 0.01 AND mean drift < 0.5 → PASS;
  < 3 valid frames → INDETERMINATE; else FAIL). Amplitude floor = max
  amplitude on the dominant structural mode × 0.01, with frames whose
  amplitude is below floor (or NaN) discarded before phase analysis.

  Per-condition JSON is emitted alongside each run's `eta_frames.nc`.

This script does NOT modify `extract_eta_frames.py` (which writes the
per-frame eta field on the production boxes) or
`compare_eta_to_cipher_v2_pump_projected.py` (the original observable
evaluator). It is a NEW downstream re-reader for closing audit failure
F3 (modal time series degenerate) on already-completed runs.

Pre-reg lineage: tests/test_basilisk_4d_regime_production_2026_05_25.md
Discipline anchors: [Outcome Agnostic], [Let the Data Speak], [Audit Protocol]
"""

import argparse
import json
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import netCDF4 as nc

try:
    from scipy.special import jn, jn_zeros
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "reprojected_modal_observables requires scipy. "
        "Install via `pip install scipy`."
    ) from e


# =============================================================================
# Basis construction — byte-for-byte identical convention to
# extract_eta_frames.build_disk_modal_basis (replicated, NOT imported, to
# avoid a hard cross-tree dependency on eta_frame_io / cymatic_discovery
# imports that the extractor pulls in at module import time).
# =============================================================================


@dataclass
class _ModalBasis:
    labels: np.ndarray            # (n_modes, 2) int
    eigenvalues: np.ndarray       # (n_modes,) float — k^2_{m,n}
    phi: np.ndarray               # (n_modes, n_r, n_theta) complex
    weights: np.ndarray           # (n_r, n_theta) real, polar area element


def build_disk_modal_basis(
    m_max: int,
    n_max: int,
    R_m: float,
    r: np.ndarray,
    theta: np.ndarray,
) -> _ModalBasis:
    """Canonical disk Bessel-Fourier basis (replicates extract_eta_frames)."""
    n_modes = (m_max + 1) * n_max
    labels = np.zeros((n_modes, 2), dtype=np.int32)
    eigenvalues = np.zeros((n_modes,), dtype=np.float64)
    phi = np.zeros((n_modes, len(r), len(theta)), dtype=np.complex128)

    for m in range(m_max + 1):
        alphas = jn_zeros(m, n_max)
        for n_idx in range(n_max):
            n = n_idx + 1
            mode_lin = m * n_max + n_idx
            alpha_mn = alphas[n_idx]
            labels[mode_lin] = (m, n)
            eigenvalues[mode_lin] = (alpha_mn / R_m) ** 2
            J_rad = jn(m, alpha_mn * r / R_m)
            ang = np.exp(1j * m * theta)
            phi[mode_lin] = J_rad[:, None] * ang[None, :]

    dr = np.gradient(r)
    dtheta = (theta[1] - theta[0]) if len(theta) > 1 else 1.0
    w_r = r * dr
    weights = w_r[:, None] * dtheta * np.ones_like(theta)[None, :]
    return _ModalBasis(
        labels=labels, eigenvalues=eigenvalues, phi=phi, weights=weights,
    )


def project_to_modes(eta_rt: np.ndarray, basis: _ModalBasis) -> np.ndarray:
    """A_{m,n} = ∫∫ η(r,θ) · conj(φ_{m,n}) · r dr dθ  (raw inner product)."""
    return np.einsum(
        "rt,mrt->m", eta_rt * basis.weights, np.conj(basis.phi)
    )


# =============================================================================
# Re-projection driver
# =============================================================================


def _infer_R(ds: nc.Dataset) -> float:
    """Pull R from the stored r-grid (r[-1]). Falls back to attribute if any."""
    r = np.array(ds.variables["r"][:], dtype=np.float64)
    return float(r[-1])


def _infer_m_n_max(labels: np.ndarray) -> tuple:
    m_max = int(labels[:, 0].max())
    n_max = int(labels[:, 1].max())
    return m_max, n_max


def reproject(nc_path: Path) -> dict:
    """Re-project η_field(t) frame-by-frame, return modal time series."""
    ds = nc.Dataset(str(nc_path))
    t = np.array(ds.variables["t"][:], dtype=np.float64)
    eta_field = np.array(ds.variables["eta_field"][:], dtype=np.float64)
    r = np.array(ds.variables["r"][:], dtype=np.float64)
    theta = np.array(ds.variables["theta"][:], dtype=np.float64)
    labels_stored = np.array(ds.variables["mode_labels"][:], dtype=np.int32)
    eigenvalues_stored = np.array(ds.variables["eigenvalues"][:], dtype=np.float64)
    drive_signal = np.array(ds.variables["drive_signal"][:], dtype=np.float64)
    ds.close()

    R = float(r[-1])
    m_max, n_max = _infer_m_n_max(labels_stored)
    basis = build_disk_modal_basis(
        m_max=m_max, n_max=n_max, R_m=R, r=r, theta=theta,
    )

    # Sanity: the basis labels and eigenvalues must agree with what the
    # original extractor wrote. If they diverge, the convention has drifted
    # and downstream O_C reads are not comparable to the v1/v2 mode indices.
    if not np.array_equal(basis.labels, labels_stored):
        raise RuntimeError(
            f"mode_labels mismatch vs stored basis: "
            f"basis[:5]={basis.labels[:5].tolist()} vs "
            f"stored[:5]={labels_stored[:5].tolist()}"
        )
    if not np.allclose(basis.eigenvalues, eigenvalues_stored, rtol=1e-9):
        raise RuntimeError(
            "eigenvalues mismatch vs stored basis (convention drift)"
        )

    n_time = eta_field.shape[0]
    n_modes = basis.labels.shape[0]
    modal_amps = np.zeros((n_time, n_modes), dtype=np.complex128)

    # Frame 0 is typically all-NaN from the empty-facet seed in extract_eta_frames
    # (see _parse_heights_file empty-rows branch + cartesian_to_polar NaN→0
    # fill). We replicate that by NaN-zeroing the eta field at projection time;
    # frames with finite content project normally.
    for k in range(n_time):
        eta_rt = eta_field[k]
        if np.any(np.isnan(eta_rt)):
            eta_rt = np.where(np.isnan(eta_rt), 0.0, eta_rt)
        modal_amps[k] = project_to_modes(eta_rt, basis)

    return {
        "t": t,
        "drive_signal": drive_signal,
        "modal_amplitudes_real": modal_amps.real,
        "modal_amplitudes_imag": modal_amps.imag,
        "mode_labels": basis.labels,
        "eigenvalues": basis.eigenvalues,
        "R_m": R,
        "n_r": int(r.size),
        "n_theta": int(theta.size),
        "m_max": m_max,
        "n_max": n_max,
    }


# =============================================================================
# O_C observable on re-projected modal time series — IDENTICAL threshold
# logic to compare_eta_to_cipher_v2_pump_projected.observable_C_f120_rocking
# =============================================================================


@dataclass
class ObservableResult:
    name: str
    value: object
    cipher_prediction: object
    verdict: str
    note: str = ""


def observable_C_f120_rocking_reprojected(
    re_amps: np.ndarray,    # (n_frames, n_modes)
    im_amps: np.ndarray,    # (n_frames, n_modes)
    labels: np.ndarray,     # (n_modes, 2) int
) -> ObservableResult:
    A_t = np.sqrt(re_amps ** 2 + im_amps ** 2)
    mask = labels[:, 0].astype(int) > 0
    struct_idx = np.where(mask)[0]
    n_frames = A_t.shape[0]

    # Dominant structural mode by time-averaged amplitude on m>0 subspace,
    # matching compare_eta_to_cipher_v2_pump_projected exactly.
    A_struct = A_t[:, struct_idx]
    # Frame 0 (seed flat-surface) projects to all-zero; that's fine — its
    # contribution to the mean is zero and won't displace the argmax.
    mean_A_struct = np.nan_to_num(A_struct, nan=0.0).mean(axis=0)
    dom_idx = int(struct_idx[int(np.argmax(mean_A_struct))])
    m_dom, n_dom = int(labels[dom_idx, 0]), int(labels[dom_idx, 1])

    dom_amp = A_t[:, dom_idx]
    peak = float(np.nanmax(dom_amp))
    amp_floor = max(peak * 0.01, 1e-15)
    valid = (dom_amp >= amp_floor) & ~np.isnan(dom_amp)
    n_valid = int(valid.sum())

    if n_valid < 3:
        return ObservableResult(
            name="O_C_f120_rocking_reprojected",
            value={
                "dominant_structural_mode": [m_dom, n_dom],
                "n_valid_frames": n_valid, "n_total_frames": n_frames,
                "peak_amp": peak, "amp_floor": amp_floor,
            },
            cipher_prediction=(
                "Time-varying phase with non-monotonic rocking signature"
            ),
            verdict="INDETERMINATE",
            note=(f"Too few frames ({n_valid}/{n_frames}) above "
                  f"amplitude floor for phase analysis"),
        )

    vi = np.where(valid)[0]
    phases = np.arctan2(im_amps[vi, dom_idx], re_amps[vi, dom_idx])
    phase_diffs = np.diff(np.unwrap(phases))
    var_diff = float(np.var(phase_diffs))
    mean_diff = float(np.abs(np.mean(phase_diffs)))

    rocking = var_diff > 0.01 and mean_diff < 0.5
    verdict = "PASS" if rocking else "FAIL"
    return ObservableResult(
        name="O_C_f120_rocking_reprojected",
        value={
            "dominant_structural_mode": [m_dom, n_dom],
            "phase_diff_variance": var_diff,
            "phase_diff_mean_abs": mean_diff,
            "n_valid_frames": n_valid, "n_total_frames": n_frames,
            "peak_amp": peak, "amp_floor": amp_floor,
        },
        cipher_prediction=(
            "Time-varying phase with non-monotonic rocking signature"
        ),
        verdict=verdict,
        note=(f"[structural mode {(m_dom, n_dom)}, re-projected] "
              f"phase var={var_diff:.4f}, mean drift={mean_diff:.4f} "
              f"({n_valid}/{n_frames} valid)"),
    )


# =============================================================================
# Per-condition emit
# =============================================================================


@dataclass
class ReprojectionReport:
    input_nc: str
    n_frames: int
    duration_s: float
    R_m: float
    n_r: int
    n_theta: int
    m_max: int
    n_max: int
    o_c_result: dict
    modal_time_series: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    projection_convention: str = (
        "canonical_disk_bessel_fourier_phi_mn_J_m(alpha_mn r/R) exp(i m theta); "
        "raw inner product weighted by polar area element r dr dtheta; "
        "no Bessel-norm normalization (matches extract_eta_frames "
        "build_disk_modal_basis + project_to_modes)"
    )


def evaluate(nc_path: Path, include_full_series: bool = True) -> ReprojectionReport:
    proj = reproject(nc_path)
    t = proj["t"]
    re_amps = proj["modal_amplitudes_real"]
    im_amps = proj["modal_amplitudes_imag"]
    labels = proj["mode_labels"]

    o_c = observable_C_f120_rocking_reprojected(re_amps, im_amps, labels)

    modal_ts: dict = {}
    if include_full_series:
        # Store amplitude magnitudes per mode per frame so downstream
        # auditors can inspect without rerunning. (Complex parts dropped
        # for compactness; phase is derivable from re/im at the dominant
        # mode which we store separately.)
        A_t = np.sqrt(re_amps ** 2 + im_amps ** 2)
        modal_ts = {
            "t": t.tolist(),
            "mode_labels": labels.tolist(),
            "abs_amplitudes": A_t.tolist(),
            # Dominant-mode re/im so the phase plot can be reconstructed.
            "dominant_structural_mode": o_c.value.get(
                "dominant_structural_mode", None
            ),
        }
        if "dominant_structural_mode" in o_c.value:
            m_dom, n_dom = o_c.value["dominant_structural_mode"]
            for k_lin in range(labels.shape[0]):
                if (int(labels[k_lin, 0]) == m_dom
                        and int(labels[k_lin, 1]) == n_dom):
                    modal_ts["dominant_mode_re"] = re_amps[:, k_lin].tolist()
                    modal_ts["dominant_mode_im"] = im_amps[:, k_lin].tolist()
                    break

    duration_s = float(t[-1]) - float(t[0])
    return ReprojectionReport(
        input_nc=str(nc_path),
        n_frames=int(t.size),
        duration_s=duration_s,
        R_m=proj["R_m"],
        n_r=proj["n_r"],
        n_theta=proj["n_theta"],
        m_max=proj["m_max"],
        n_max=proj["n_max"],
        o_c_result=asdict(o_c),
        modal_time_series=modal_ts,
    )


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Re-project eta_field(t) onto Bessel-Fourier basis frame-by-frame "
            "and re-measure cipher O_C (F120 phase-rocking)."
        )
    )
    ap.add_argument("nc_path", type=Path)
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument(
        "--no-full-series", action="store_true",
        help="Omit per-mode per-frame amplitude time series from the JSON.",
    )
    args = ap.parse_args(argv)
    if not args.nc_path.is_file():
        print(f"ERROR: {args.nc_path} not found", file=sys.stderr)
        return 1
    report = evaluate(
        args.nc_path,
        include_full_series=(not args.no_full_series),
    )
    out_path = (
        args.output_json
        or args.nc_path.with_name("reprojected_observables.json")
    )
    with open(out_path, "w") as f:
        json.dump(asdict(report), f, indent=2, default=str)

    print(f"=== Re-projection report ===")
    print(f"  Input:    {report.input_nc}")
    print(f"  Frames:   {report.n_frames} ({report.duration_s:.3f} s)")
    print(f"  R:        {report.R_m:.4f} m  (n_r={report.n_r}, "
          f"n_theta={report.n_theta}; m_max={report.m_max}, n_max={report.n_max})")
    o_c = report.o_c_result
    marker = (
        "PASS" if o_c["verdict"] == "PASS"
        else ("FAIL" if o_c["verdict"] == "FAIL" else "INDET")
    )
    print(f"  O_C [{marker}]: {o_c['note']}")
    print(f"\nWritten to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
