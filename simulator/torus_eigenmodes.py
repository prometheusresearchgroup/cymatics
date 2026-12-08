"""Curved-torus Laplace-Beltrami eigenmode solver (A2 upgrade).

Per-m Laplace-Beltrami eigenproblem on an embedded torus (R, r), solved by
Fourier pseudospectral collocation on the periodic poloidal angle v.

This module is a scientific-instrument upgrade (A2) added 2026-05-23. It
replaces the flat-torus eigenmode approximation k^2 = (m_u/R)^2 + (m_v/r)^2
used in Substrate A with the proper Laplace-Beltrami eigenproblem on the
curved torus surface. The flat-Cartesian-product throws away curvature-induced
(m_u, m_v) coupling; A2's exact eigenmodes carry it.

CITATIONS (call-site)
=====================
  [1] M. Encinosa & B. Etemadi, "Power series Schrodinger eigenfunctions for
      a particle on the torus", arXiv:quant-ph/0205001 (2002).
      Eq. (7) — the per-m ODE; Tables 1-3 — sample eigenvalues at alpha=0.5.
  [2] L.-M. Imbert-Gerard & L. Greengard, "Pseudo-spectral methods for the
      Laplace-Beltrami equation and the Hodge decomposition on surfaces of
      genus one", Numer. Meth. PDEs 33(3) 941 (2017); arXiv:1608.04436.
      Method-confirmation: Fourier pseudospectral on surfaces of revolution.
  [Trefethen2000] L. N. Trefethen, "Spectral Methods in MATLAB", SIAM 2000.
      Eqs. (3.11)-(3.12): Fourier 1st/2nd periodic derivative matrices.
  [doCarmo1992] M. P. do Carmo, "Riemannian Geometry", Birkhauser 1992 §1.4
      — Laplace-Beltrami operator in divergence form.
  [Wikipedia-Torus] Wikipedia, "Torus" (retrieved 2026-05-23) — independent
      sign cross-check on the first-derivative coefficient.

MATHEMATICAL CONTRACT
=====================
Surface metric in (u, v) on the embedded torus:
    g_uu = (R + r*cos v)^2,   g_vv = r^2,   g_uv = 0
    sqrt|g| = r*(R + r*cos v)
Laplace-Beltrami:
    Delta_g psi = (1/(r(R+r*cos v))) * [
        d/du( (r/(R+r*cos v)) d psi/du )
      + d/dv( ((R+r*cos v)/r) d psi/dv ) ]

Toroidal u is cyclic -> ansatz psi_{m,n}(u, v) = exp(i*m*u) * f_n(v).
Substituting into -Delta_g psi = k^2 psi gives the per-m 1D ODE in v:

  -(1/r^2) f''_n + (sin v / (r (R+r*cos v))) f'_n
    + (m^2 / (R+r*cos v)^2) f_n = k^2_{m,n} f_n           [research note eq. (1.6)]

with periodic BC f_n(0) = f_n(2*pi), f'_n(0) = f'_n(2*pi).

SIGN CORRECTION (Phase 2 amendment)
-----------------------------------
The Phase-1 spec had a "-" on the first-derivative term. The divergence
derivation gives "+", confirmed by Encinosa-Etemadi 2002 eq. (17) and the
Wikipedia 3D toroidal Laplacian. We use the corrected "+".

ORTHONORMALITY WEIGHT
---------------------
Eigenfunctions are orthonormal under weight W(v) = (R + r*cos v):
    integral_0^{2pi} f_n^*(v) f_n'(v) (R + r*cos v) dv = delta_{n n'} / (2 pi r)
The discrete operator L_m is self-adjoint under the weighted inner product;
we symmetrize via S = diag(sqrt(W)) congruence so scipy.linalg.eigh returns
the real spectrum directly. See research note A2 §2.3 option (1).
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# Cache schema version (bump when on-disk layout changes)
# ---------------------------------------------------------------------------

CACHE_SCHEMA_VERSION = "1.0"

# Default location of the catalog cache relative to the package.
_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_CACHE_DIR = (_THIS_DIR.parent.parent / "analyses" /
                     "torus_eigenmode_cache")


# ---------------------------------------------------------------------------
# Fourier differentiation matrices (Trefethen 2000 eqs. 3.11-3.12)
# ---------------------------------------------------------------------------

def fourier_diff_matrices(N: int) -> Tuple[np.ndarray, np.ndarray]:
    """Periodic Fourier 1st and 2nd derivative matrices on [0, 2*pi).

    Grid v_j = 2*pi*j/N, j = 0..N-1.  N must be even.

    Returns
    -------
    D1, D2 : ndarray, shape (N, N)
        First and second derivative matrices.  D2 is computed from the
        closed-form formula (Trefethen eq. 3.12) rather than as D1 @ D1;
        this is more accurate (avoids polynomial-aliasing growth).
    """
    if N % 2 != 0:
        raise ValueError(f"N_v must be even (Trefethen 3.11/3.12); got {N}")
    j = np.arange(N)
    k = np.arange(N)
    J, K = np.meshgrid(j, k, indexing="ij")
    diff = J - K
    # First derivative (eq. 3.11).
    with np.errstate(divide="ignore", invalid="ignore"):
        D1 = 0.5 * (-1.0) ** (diff) / np.tan(diff * np.pi / N)
    D1[J == K] = 0.0
    # Second derivative (eq. 3.12) — explicit, NOT D1 @ D1.
    with np.errstate(divide="ignore", invalid="ignore"):
        D2 = -((-1.0) ** (diff)) / (2.0 * np.sin(diff * np.pi / N) ** 2)
    D2[J == K] = -(N ** 2 + 2.0) / 12.0
    return D1, D2


# ---------------------------------------------------------------------------
# Per-m eigensolver
# ---------------------------------------------------------------------------

@dataclass
class TorusEigenCatalog:
    """Container for a (R, r) torus's eigenmode catalog.

    Attributes
    ----------
    R, r : float
        Major and minor radii (m).  Requires R > r > 0.
    m_max : int
        Highest |m| (toroidal Fourier index).  Catalog covers m = 0..m_max.
    n_max : int
        Number of poloidal eigenmodes returned per m (lowest n_max).
    N_v : int
        Fourier grid size in v.
    k_sq : ndarray, shape (m_max + 1, n_max)
        Eigenvalues k^2_{m, n} in 1/m^2.
    f_grid : ndarray, shape (m_max + 1, n_max, N_v)
        Eigenfunctions f_n(v_j), orthonormal under the surface weight
        (R + r*cos v) and the post-collocation 2*pi*r azimuthal factor.
    v_grid : ndarray, shape (N_v,)
        Collocation grid in v.
    geometry_tag : str
        String tag identifying (R, r, m_max, n_max, N_v).
    """
    R: float
    r: float
    m_max: int
    n_max: int
    N_v: int
    k_sq: np.ndarray
    f_grid: np.ndarray
    v_grid: np.ndarray
    geometry_tag: str = ""


def torus_eigenmodes(R: float, r: float, m_max: int, n_max: int,
                     N_v: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the per-m Laplace-Beltrami eigenproblem on a torus surface.

    Parameters
    ----------
    R, r : float
        Major and minor radii of the embedded torus.  Requires R > r > 0
        (no horn/spindle torus; the assembly's W = R + r*cos v must stay
        strictly positive).
    m_max : int
        Highest |m| (toroidal Fourier index) included.  Returns m = 0..m_max.
    n_max : int
        Number of poloidal eigenmodes returned per m (lowest n_max by k^2).
    N_v : int
        Fourier grid size in v.  Must be even.  Recommended:
            r/R <= 0.1:    N_v = 32
            0.1 < r/R <= 0.5: N_v = 64
            0.5 < r/R <= 0.7: N_v = 128
            0.7 < r/R       : N_v = 256, per-case validate

    Returns
    -------
    k_sq : ndarray, shape (m_max + 1, n_max)
        Eigenvalues k^2_{m, n} (1/m^2).
    f_grid : ndarray, shape (m_max + 1, n_max, N_v)
        Eigenfunctions f_n(v_j), orthonormal under weight (R + r*cos v).
    v_grid : ndarray, shape (N_v,)
        Collocation grid v_j = 2*pi*j/N_v.

    Notes
    -----
    For each m, the operator (research note A2 eq. (1.6), sign-corrected):

        L_m = -(1/r^2) D2  +  diag(sin v / (r (R + r*cos v))) D1
              + diag(m^2 / (R + r*cos v)^2)

    is self-adjoint under W = diag(R + r*cos v).  We symmetrize via
    L_tilde = S L_m S^{-1} with S = diag(sqrt(W)), then take L_tilde's
    symmetric part (the antisymmetric part is round-off noise).  scipy
    eigh on the symmetric matrix returns the real spectrum and Cartesian
    eigenvectors v_tilde; the physical f_j = v_tilde_j / sqrt(W_j) is
    orthonormal under the weighted inner product.
    """
    if not (R > r > 0):
        raise ValueError(
            f"need R > r > 0; got R={R}, r={r} (no horn-torus allowed)")
    if N_v % 2 != 0:
        raise ValueError(f"N_v must be even; got {N_v}")
    if m_max < 0 or n_max <= 0:
        raise ValueError(f"need m_max >= 0 and n_max > 0; got m_max={m_max},"
                         f" n_max={n_max}")
    if n_max > N_v:
        raise ValueError(
            f"n_max={n_max} exceeds N_v={N_v} (cannot return more "
            f"eigenmodes than the collocation grid supplies)")

    v_grid = 2.0 * np.pi * np.arange(N_v) / N_v
    D1, D2 = fourier_diff_matrices(N_v)

    cosv = np.cos(v_grid)
    sinv = np.sin(v_grid)
    Rrcosv = R + r * cosv                  # > 0 since R > r
    w = Rrcosv                              # orthonormality weight
    sqrt_w = np.sqrt(w)

    k_sq = np.empty((m_max + 1, n_max), dtype=np.float64)
    f_grid = np.empty((m_max + 1, n_max, N_v), dtype=np.float64)

    # Pre-cache the diagonal multipliers for the m-loop.
    coef_d1 = sinv / (r * Rrcosv)           # diag for D1 term
    coef_d0_base = 1.0 / Rrcosv ** 2        # multiplied by m^2

    inv_r2 = 1.0 / (r * r)

    for m in range(m_max + 1):
        # Build L_m (research note eq. (1.6), sign-corrected):
        #   L_m = -1/r^2 * D2 + diag(coef_d1) @ D1 + diag(m^2 * coef_d0_base)
        L = (-inv_r2) * D2 + coef_d1[:, None] * D1
        # Add the diagonal m^2 / (R + r cos v)^2 term in-place.
        diag_idx = np.arange(N_v)
        L[diag_idx, diag_idx] += (m * m) * coef_d0_base

        # Symmetrize via S = diag(sqrt(W)) congruence:
        #   L_conj = S @ L @ S^{-1}    (i.e. row-scale by sqrt_w, col-scale
        #                               by 1/sqrt_w)
        L_conj = sqrt_w[:, None] * L * (1.0 / sqrt_w)[None, :]
        # Symmetric part (antisymmetric part is float-precision noise once
        # the operator's true self-adjointness is exposed).
        L_sym = 0.5 * (L_conj + L_conj.T)

        eigvals, eigvecs = eigh(L_sym)
        # Eigenvalues are sorted ascending; keep the lowest n_max.
        k_sq[m] = eigvals[:n_max]
        for nn in range(n_max):
            # Un-weight: physical f_j = v_tilde_j / sqrt(W_j).
            f_grid[m, nn] = eigvecs[:, nn] / sqrt_w

    return k_sq, f_grid, v_grid


# ---------------------------------------------------------------------------
# NetCDF cache I/O
# ---------------------------------------------------------------------------

def _geometry_tag(R: float, r: float, m_max: int, n_max: int, N_v: int) -> str:
    return (f"R={R:.6f}_r={r:.6f}_mmax={m_max}_nmax={n_max}_Nv={N_v}"
            f"_schema={CACHE_SCHEMA_VERSION}")


def _git_commit_hash() -> str:
    """Best-effort git commit hash for the manifest. Returns 'unknown' if
    the repo is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_THIS_DIR, check=False,
            capture_output=True, text=True, timeout=2.0,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def cache_path(R: float, r: float, cache_dir: Optional[Path] = None) -> Path:
    """Return the cache file path for a (R, r) torus."""
    cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"cache_R{R:.4f}_r{r:.4f}.nc"


def save_catalog(catalog: TorusEigenCatalog,
                  path: Optional[Path] = None,
                  cache_dir: Optional[Path] = None) -> Path:
    """Save an eigenmode catalog to NetCDF.

    Uses xarray (NetCDF4 backend) — if unavailable, falls back to scipy.io's
    classic NetCDF3 writer.
    """
    if path is None:
        path = cache_path(catalog.R, catalog.r, cache_dir=cache_dir)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    citations = [
        "Encinosa-Etemadi 2002 arXiv:quant-ph/0205001",
        "Imbert-Gerard-Greengard 2017 Numer.Meth.PDEs 33 941",
        "Trefethen 2000 SIAM (eqs. 3.11-3.12)",
        "do Carmo 1992 Riemannian Geometry sec. 1.4",
        "Wikipedia Torus (retrieved 2026-05-23) — sign cross-check",
    ]
    simplifications = [
        "ODE first-derivative sign corrected: + sin v / (r (R + r cos v));"
        " confirmed via Encinosa-Etemadi 2002 eq. (17) + Wikipedia.",
        "Symmetric-congruence assembly via S = diag(sqrt(R + r cos v));"
        " requires R > r > 0 (no horn-torus singularity).",
        "Discrete operator built on Fourier collocation (Trefethen eq. 3.11/"
        "3.12).  Exponential convergence for analytic data; convergence "
        "rate sigma = arccosh(R/r).",
        "Encinosa-Etemadi 2002 reports beta = k^2 r^2 dimensionless; this "
        "catalog stores dimensional k_sq (1/m^2).",
    ]

    try:
        import xarray as xr

        ds = xr.Dataset(
            {
                "k_sq": (("m_idx", "n_idx"), catalog.k_sq),
                "f_grid": (("m_idx", "n_idx", "v_idx"), catalog.f_grid),
                "v": (("v_idx",), catalog.v_grid),
            },
            coords={
                "m_idx": np.arange(catalog.m_max + 1),
                "n_idx": np.arange(catalog.n_max),
                "v_idx": np.arange(catalog.N_v),
            },
            attrs={
                "schema_version": CACHE_SCHEMA_VERSION,
                "R": float(catalog.R),
                "r": float(catalog.r),
                "m_max": int(catalog.m_max),
                "n_max": int(catalog.n_max),
                "N_v": int(catalog.N_v),
                "geometry_tag": catalog.geometry_tag,
                "code_version": _git_commit_hash(),
                "citations": "; ".join(citations),
                "simplifications_declared": " || ".join(simplifications),
                "ode_eq_ref": "research note A2 eq. (1.6) sign-corrected",
                "numerical_method_tag": (
                    "fourier_pseudospectral_periodic_v_symmetric_congruence"
                ),
                "build_time_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        ds.to_netcdf(path, format="NETCDF4")
        return path
    except ImportError:
        # Fallback: scipy.io netcdf_file (NetCDF3 classic).
        from scipy.io import netcdf_file
        with netcdf_file(str(path), "w") as nc:
            nc.createDimension("m_idx", catalog.m_max + 1)
            nc.createDimension("n_idx", catalog.n_max)
            nc.createDimension("v_idx", catalog.N_v)
            k = nc.createVariable("k_sq", "d", ("m_idx", "n_idx"))
            k[:] = catalog.k_sq
            f = nc.createVariable("f_grid", "d", ("m_idx", "n_idx", "v_idx"))
            f[:] = catalog.f_grid
            v = nc.createVariable("v", "d", ("v_idx",))
            v[:] = catalog.v_grid
            nc.schema_version = CACHE_SCHEMA_VERSION
            nc.R = float(catalog.R)
            nc.r = float(catalog.r)
            nc.m_max = int(catalog.m_max)
            nc.n_max = int(catalog.n_max)
            nc.N_v = int(catalog.N_v)
            nc.geometry_tag = catalog.geometry_tag
            nc.code_version = _git_commit_hash()
            nc.citations = "; ".join(citations)
            nc.simplifications_declared = " || ".join(simplifications)
            nc.ode_eq_ref = "research note A2 eq. (1.6) sign-corrected"
            nc.numerical_method_tag = (
                "fourier_pseudospectral_periodic_v_symmetric_congruence")
            nc.build_time_utc = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return path


def load_catalog(R: float, r: float, m_max: int, n_max: int, N_v: int,
                 cache_dir: Optional[Path] = None,
                 ) -> Optional[TorusEigenCatalog]:
    """Load a cached eigenmode catalog if one matches the (R, r, m_max,
    n_max, N_v) tuple; otherwise return None.

    Hits are exact (no silent re-interpolation).  The caller decides whether
    to rebuild on miss.
    """
    path = cache_path(R, r, cache_dir=cache_dir)
    if not path.exists():
        return None
    tag_expected = _geometry_tag(R, r, m_max, n_max, N_v)
    try:
        import xarray as xr
        with xr.open_dataset(path) as ds:
            if (int(ds.attrs.get("m_max", -1)) != m_max or
                    int(ds.attrs.get("n_max", -1)) != n_max or
                    int(ds.attrs.get("N_v", -1)) != N_v or
                    str(ds.attrs.get("schema_version", "")) !=
                    CACHE_SCHEMA_VERSION):
                return None
            return TorusEigenCatalog(
                R=float(ds.attrs["R"]),
                r=float(ds.attrs["r"]),
                m_max=int(ds.attrs["m_max"]),
                n_max=int(ds.attrs["n_max"]),
                N_v=int(ds.attrs["N_v"]),
                k_sq=ds["k_sq"].values.copy(),
                f_grid=ds["f_grid"].values.copy(),
                v_grid=ds["v"].values.copy(),
                geometry_tag=str(ds.attrs.get("geometry_tag", tag_expected)),
            )
    except ImportError:
        from scipy.io import netcdf_file
        with netcdf_file(str(path), "r") as nc:
            if (int(getattr(nc, "m_max", -1)) != m_max or
                    int(getattr(nc, "n_max", -1)) != n_max or
                    int(getattr(nc, "N_v", -1)) != N_v):
                return None
            schema = getattr(nc, "schema_version", b"")
            if isinstance(schema, bytes):
                schema = schema.decode()
            if schema != CACHE_SCHEMA_VERSION:
                return None
            return TorusEigenCatalog(
                R=float(getattr(nc, "R")),
                r=float(getattr(nc, "r")),
                m_max=int(getattr(nc, "m_max")),
                n_max=int(getattr(nc, "n_max")),
                N_v=int(getattr(nc, "N_v")),
                k_sq=nc.variables["k_sq"][:].copy(),
                f_grid=nc.variables["f_grid"][:].copy(),
                v_grid=nc.variables["v"][:].copy(),
                geometry_tag=tag_expected,
            )


def build_or_load_catalog(R: float, r: float, m_max: int, n_max: int,
                           N_v: int,
                           cache_dir: Optional[Path] = None,
                           force_rebuild: bool = False,
                           ) -> TorusEigenCatalog:
    """Convenience wrapper: load the catalog if cached, else build + save."""
    if not force_rebuild:
        cached = load_catalog(R, r, m_max, n_max, N_v, cache_dir=cache_dir)
        if cached is not None:
            return cached
    k_sq, f_grid, v_grid = torus_eigenmodes(R, r, m_max, n_max, N_v)
    catalog = TorusEigenCatalog(
        R=R, r=r, m_max=m_max, n_max=n_max, N_v=N_v,
        k_sq=k_sq, f_grid=f_grid, v_grid=v_grid,
        geometry_tag=_geometry_tag(R, r, m_max, n_max, N_v),
    )
    save_catalog(catalog, cache_dir=cache_dir)
    return catalog


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------

def _flat_eigenvalues(R: float, r: float, m_max: int, n_max: int,
                       ) -> np.ndarray:
    """Flat-torus eigenvalue grid k^2 = (m/R)^2 + (n/r)^2.

    n indexes the lowest n_max poloidal modes 0, 1, 1, 2, 2, 3, 3, ...
    (cos/sin pairs for each |n|>0) so we list the multiplicities the curved
    solver naturally produces: each |n|>0 appears TWICE, and n=0 once.
    """
    flat = np.empty((m_max + 1, n_max))
    # Build the sequence 0, 1, 1, 2, 2, 3, 3, ... of length n_max:
    seq = [0]
    nn = 1
    while len(seq) < n_max:
        seq.append(nn)
        if len(seq) < n_max:
            seq.append(nn)
        nn += 1
    seq = np.array(seq[:n_max])
    for m in range(m_max + 1):
        flat[m] = (m / R) ** 2 + (seq / r) ** 2
        flat[m].sort()
    return flat


def self_test(verbose: bool = True) -> dict:
    """Run the three validation gates.  Returns a dict of measurements."""
    results = {}

    # ---------------------------------------------------------------- Gate 1
    # Flat-limit recovery at r/R = 0.01.
    R, r = 1.0, 0.01
    m_max, n_max, N_v = 4, 5, 64
    k_sq, _, _ = torus_eigenmodes(R, r, m_max=m_max, n_max=n_max, N_v=N_v)
    flat = _flat_eigenvalues(R, r, m_max, n_max)
    # Drop the trivial m=0 n=0 zero eigenvalue from both — the constant on
    # the surface always has k^2 = 0 and is not a meaningful match-target.
    k_flat = k_sq.flatten()
    f_flat = flat.flatten()
    # Tag-and-sort to compare on aligned indices; the flat formula and the
    # solver both order by k^2 within each m, so element-wise on (m, n) is OK.
    rel_err = np.where(np.abs(f_flat) > 1e-12,
                       (k_flat - f_flat) / np.maximum(np.abs(f_flat), 1e-30),
                       k_flat - f_flat)
    # Use only the lowest-10 by flat-k^2.
    order_lowest10 = np.argsort(f_flat)[:10]
    rel_err_low10 = rel_err[order_lowest10]
    # Skip the trivial-zero pair from "rel_err" (where both are zero ->
    # division by ~0 produces NaN).
    finite = np.isfinite(rel_err_low10)
    max_abs_rel = float(np.max(np.abs(rel_err_low10[finite]))) if (
        finite.any()) else 0.0
    gate1_pass = max_abs_rel < 0.01
    results["gate1_flat_limit_max_rel_err"] = max_abs_rel
    results["gate1_pass"] = gate1_pass
    if verbose:
        print(f"GATE 1 — flat-limit recovery at r/R=0.01")
        print(f"  max |Delta k^2 / k^2_flat| on lowest 10 = "
              f"{max_abs_rel:.6e}")
        print(f"  pass (<1%): {gate1_pass}")
        print()

    # ---------------------------------------------------------------- Gate 2
    # Curvature-shift quantification.
    if verbose:
        print(f"GATE 2 — curvature-shift table")
    gate2_table = {}
    for ratio in (0.1, 0.2, 0.3, 0.5):
        R2, r2 = 1.0, ratio
        N_v2 = 64 if ratio <= 0.5 else 128
        k_sq2, _, _ = torus_eigenmodes(R2, r2, m_max=4, n_max=5, N_v=N_v2)
        flat2 = _flat_eigenvalues(R2, r2, 4, 5)
        with np.errstate(divide="ignore", invalid="ignore"):
            shifts = (k_sq2 - flat2) / np.where(
                np.abs(flat2) > 1e-12, flat2, np.nan)
        # Lowest 10 by flat.
        flat_flat = flat2.flatten()
        shift_flat = shifts.flatten()
        order = np.argsort(flat_flat)
        idx = order[1:11]   # drop the zero
        gate2_table[ratio] = {
            "flat_lowest10": flat_flat[idx].tolist(),
            "curved_lowest10": k_sq2.flatten()[idx].tolist(),
            "rel_shift_lowest10": shift_flat[idx].tolist(),
            "mean_abs_rel_shift": float(
                np.nanmean(np.abs(shift_flat[idx]))),
            "max_abs_rel_shift": float(
                np.nanmax(np.abs(shift_flat[idx]))),
            "N_v": N_v2,
        }
        if verbose:
            print(f"  r/R={ratio}  mean|Δk²/k²|={gate2_table[ratio]['mean_abs_rel_shift']:.4e}"
                  f"  max|Δk²/k²|={gate2_table[ratio]['max_abs_rel_shift']:.4e}"
                  f"  (N_v={N_v2})")
    results["gate2_table"] = gate2_table
    if verbose:
        print()

    # ---------------------------------------------------------------- Gate 3
    # Encinosa-Etemadi 2002 published-anchor check.
    # alpha = r/R = 0.5; set R=2, r=1 so beta = k^2 r^2 = k_sq * 1 = k_sq.
    # Tables 1-3 publish POSITIVE-PARITY eigenvalues.  Our solver returns
    # the full spectrum (both parities), so we expect the published values
    # to appear as SOME of the lowest eigenvalues (interleaved with
    # negative-parity siblings).
    R3, r3 = 2.0, 1.0
    N_v3 = 64
    k_sq3, _, _ = torus_eigenmodes(R3, r3, m_max=5, n_max=8, N_v=N_v3)
    beta = k_sq3 * (r3 * r3)
    # Published "DE" column from Tables 1-3 (positive parity):
    encinosa_DE = {
        0: [1.122286, 4.051722, 9.041070],
        1: [0.249368, 1.663015, 4.476693],
        5: [3.705428, 8.853640, 15.164615],
    }
    gate3_results = {"alpha_eq_rOverR": 0.5, "R": R3, "r": r3, "N_v": N_v3,
                     "match_table": {}}
    max_rel_err_anchor = 0.0
    n_matches = 0
    for m_published, ref_list in encinosa_DE.items():
        beta_solver = beta[m_published]
        matches = []
        for ref in ref_list:
            # Find the nearest computed beta among the lowest n_max.
            diffs = np.abs(beta_solver - ref)
            idx_near = int(np.argmin(diffs))
            beta_match = float(beta_solver[idx_near])
            rel_err = abs(beta_match - ref) / ref
            matches.append({"ref": ref, "match": beta_match,
                            "abs_err": float(diffs[idx_near]),
                            "rel_err": rel_err,
                            "matched_n_idx": idx_near})
            max_rel_err_anchor = max(max_rel_err_anchor, rel_err)
            n_matches += 1
        gate3_results["match_table"][m_published] = matches
    gate3_results["max_rel_err"] = max_rel_err_anchor
    gate3_results["n_matches"] = n_matches
    gate3_results["pass"] = max_rel_err_anchor < 0.02
    results["gate3"] = gate3_results
    if verbose:
        print(f"GATE 3 — Encinosa-Etemadi 2002 anchor at alpha=r/R=0.5")
        for m_published, ref_list in encinosa_DE.items():
            print(f"  m={m_published}:")
            for match in gate3_results["match_table"][m_published]:
                print(f"    beta_ref = {match['ref']:.6f}  "
                      f"beta_solver = {match['match']:.6f}  "
                      f"rel_err = {match['rel_err']:.3e}  "
                      f"(matched n_idx={match['matched_n_idx']})")
        print(f"  max rel err = {max_rel_err_anchor:.3e}")
        print(f"  pass (<2%): {gate3_results['pass']}")
        print()

    # ---------------------------------------------------------------- Convergence check
    if verbose:
        print("CONVERGENCE — N_v 32 -> 64 -> 128 -> 256 at r/R=0.5 (R=2, r=1)")
    drifts = {}
    prev = None
    for N in (32, 64, 128, 256):
        k_sq_N, _, _ = torus_eigenmodes(2.0, 1.0, m_max=2, n_max=8, N_v=N)
        lowest = k_sq_N.flatten()
        lowest.sort()
        lowest10 = lowest[:11]   # incl. trivial-zero, then drop
        # Drop the trivial zero.
        lowest10 = lowest10[np.abs(lowest10) > 1e-10][:10]
        if prev is not None:
            rel = np.max(np.abs((lowest10 - prev) / prev))
            drifts[f"{prev_N}->{N}"] = float(rel)
            if verbose:
                print(f"  N_v {prev_N:3d} -> {N:3d}: max rel drift on lowest"
                      f" 10 = {rel:.3e}")
        prev = lowest10
        prev_N = N
    results["convergence_drift"] = drifts

    return results


def main():
    """Phase-3 self-test entry point."""
    import json

    out_dir = (_THIS_DIR.parent.parent / "analyses" /
               "torus_eigenmode_cache")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("A2 — Curved-torus Laplace-Beltrami eigenmode self-test")
    print("=" * 78)
    print()
    results = self_test(verbose=True)

    # Build and save the canonical caches for the named regime presets.
    # We compute over the alpha presets actually used by Substrate A
    # (3D_regime, 4D_regime, canonical_toroidal, standard_donut) plus the
    # flat-limit and Encinosa anchor.
    print("=" * 78)
    print("Building canonical catalogs for Substrate A presets")
    print("=" * 78)
    canonical = [
        # (alpha_deg or label, R, r, m_max, n_max, N_v)
        ("flat_limit_001",   1.0, 0.01,  4, 8, 64),
        ("encinosa_anchor",  2.0, 1.0,   5, 8, 64),
        ("3D_regime_R0.08",  0.08, 0.08 / (1.0 + math.tan(math.radians(36.0))),
                                       16, 8, 64),
        ("4D_regime_R0.08",  0.08, 0.04, 16, 8, 64),
        ("canonical_toroidal_R0.08", 0.08, 0.08 / (1.0 + math.tan(math.radians(61.7))),
                                       16, 8, 64),
        ("standard_donut_R0.08",     0.08, 0.08 / (1.0 + math.tan(math.radians(75.0))),
                                       16, 8, 64),
    ]
    catalog_paths = []
    for label, R, r, m_max, n_max, N_v in canonical:
        catalog = build_or_load_catalog(R, r, m_max, n_max, N_v,
                                        force_rebuild=True)
        p = cache_path(R, r)
        catalog_paths.append({"label": label, "path": str(p),
                              "R": R, "r": r, "r_over_R": r / R,
                              "m_max": m_max, "n_max": n_max, "N_v": N_v})
        print(f"  built {label}: r/R={r/R:.4f}, path={p}")
    print()

    # Persist self-test JSON next to the caches.
    summary_path = out_dir / "self_test_results.json"
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "code_version": _git_commit_hash(),
        "results": results,
        "canonical_catalogs": catalog_paths,
        "encinosa_etemadi_2002_tables_transcribed": {
            "source": "arXiv:quant-ph/0205001, Tables 1-3 (DE column)",
            "alpha_eq_rOverR": 0.5,
            "tables": {
                "table1_m=0_positive_parity": {
                    "E1": 1.122286, "E2": 4.051722, "E3": 9.041070,
                },
                "table2_m=1_positive_parity": {
                    "E1": 0.249368, "E2": 1.663015, "E3": 4.476693,
                },
                "table3_m=5_positive_parity": {
                    "E1": 3.705428, "E2": 8.853640, "E3": 15.164615,
                },
            },
            "note_on_parity": (
                "Encinosa & Etemadi solve the Hamiltonian H = -1/2 * grad^2 "
                "and report 2E = k^2 r^2 = beta (positive-parity branch). "
                "Tables 4-5 are sample wave functions, not match-targets. "
                "Our full-spectrum Fourier solver returns BOTH parities; "
                "the published positive-parity entries appear among our "
                "lowest eigenvalues and are picked out by nearest-neighbor "
                "matching."
            ),
        },
        "build_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime()),
    }
    summary_path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Self-test summary -> {summary_path}")
    print()

    # Overall verdict.
    g1 = results["gate1_pass"]
    g3 = results["gate3"]["pass"]
    print("=" * 78)
    print("OVERALL VERDICT")
    print("=" * 78)
    print(f"  Gate 1 (flat-limit recovery):     "
          f"{'PASS' if g1 else 'FAIL'}")
    print(f"  Gate 2 (curvature quantification): N/A (quantification only)")
    print(f"  Gate 3 (Encinosa-Etemadi anchor): "
          f"{'PASS' if g3 else 'FAIL'}")
    print()


if __name__ == "__main__":
    main()
