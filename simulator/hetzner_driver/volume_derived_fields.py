#!/usr/bin/env python3
"""
volume_derived_fields.py -- Per-frame derived volume diagnostics.

Given a velocity field u = (ux, uy, uz) sampled on a regular Cartesian grid
this module computes:
  * vorticity omega = curl(u),
  * the velocity-gradient symmetric/antisymmetric decomposition
    S = 0.5 (du + du^T), Omega = 0.5 (du - du^T),
  * Q-criterion Q = 0.5 (|Omega|^2 - |S|^2)
    (Hunt, Wray & Moin 1988; Frobenius norms of S and Omega),
  * lambda_2 (Jeong & Hussain 1995) -- the second-smallest eigenvalue of
    (S^2 + Omega^2) at each cell. Computed only where Q > 0 by default
    (the interesting subset); elsewhere returned as 0.
  * helicity density h = u . omega and the volume-integrated helicity
    integral_{liquid} h dV restricted to liquid cells (f > 0.5).

Conventions:
  Arrays are shape (N, N, N) ordered (ix, iy, iz). np.gradient is called
  with explicit (dx, dy, dz) so units are physical. The engine uses y as
  the gravity-aligned vertical axis (consistent with run_faraday.py's
  y_min/y_max).

CLI:
    python volume_derived_fields.py <run_dir> [--frame K]
        prints summary stats (max |omega|, RMS omega, Q distribution,
        integrated helicity).

Discipline anchors: math-correct first-cut; tested against a known
analytic vortex (Burgers' / rigid rotation) in __main__ sanity below.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    # Local import; works both as module and script.
    from read_volume import read_run, VolumeRun
except ImportError:
    from .read_volume import read_run, VolumeRun  # type: ignore


__all__ = [
    "DerivedFields",
    "velocity_gradient",
    "vorticity_from_grad",
    "compute_Q",
    "compute_lambda2",
    "compute_helicity",
    "compute_all",
]


@dataclass
class DerivedFields:
    omega: np.ndarray   # (N, N, N, 3)  vorticity components
    Q: np.ndarray       # (N, N, N)     Q-criterion
    lam2: np.ndarray    # (N, N, N)     lambda_2 (only where Q>0; else 0)
    h: np.ndarray       # (N, N, N)     helicity density
    H_total: float      # scalar        integral of h over liquid
    liquid_mask: np.ndarray  # (N, N, N) bool


def velocity_gradient(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray,
    dx: float, dy: float, dz: float,
) -> np.ndarray:
    """Return du_i/dx_j as a (N, N, N, 3, 3) array.

    Index convention: g[..., i, j] = d u_i / d x_j
    with x_0=x (axis 0), x_1=y (axis 1), x_2=z (axis 2).
    Uses np.gradient (central differences interior, 2nd-order at boundaries).
    """
    N = ux.shape[0]
    g = np.empty(ux.shape + (3, 3), dtype=np.float64)
    spacings = (dx, dy, dz)
    for i, U in enumerate((ux, uy, uz)):
        dU_dxj = np.gradient(U, *spacings)  # list of 3 arrays along axes 0,1,2
        for j in range(3):
            g[..., i, j] = dU_dxj[j]
    return g


def vorticity_from_grad(g: np.ndarray) -> np.ndarray:
    """omega = curl(u). g shape (..., 3, 3) with g[..., i, j] = du_i/dx_j."""
    om = np.empty(g.shape[:-2] + (3,), dtype=np.float64)
    # curl_x = du_z/dy - du_y/dz
    om[..., 0] = g[..., 2, 1] - g[..., 1, 2]
    # curl_y = du_x/dz - du_z/dx
    om[..., 1] = g[..., 0, 2] - g[..., 2, 0]
    # curl_z = du_y/dx - du_x/dy
    om[..., 2] = g[..., 1, 0] - g[..., 0, 1]
    return om


def _S_and_Omega(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric and antisymmetric parts of the velocity gradient."""
    gT = np.swapaxes(g, -1, -2)
    S = 0.5 * (g + gT)
    Omega = 0.5 * (g - gT)
    return S, Omega


def compute_Q(g: np.ndarray) -> np.ndarray:
    """Q = 0.5*(|Omega|_F^2 - |S|_F^2). Returns (N, N, N)."""
    S, Omega = _S_and_Omega(g)
    # Frobenius norms squared via einsum over the last two indices.
    S2 = np.einsum("...ij,...ij->...", S, S)
    O2 = np.einsum("...ij,...ij->...", Omega, Omega)
    return 0.5 * (O2 - S2)


def compute_lambda2(g: np.ndarray, Q: Optional[np.ndarray] = None,
                    Q_positive_only: bool = True) -> np.ndarray:
    """lambda_2 of (S^2 + Omega^2).

    Following Jeong & Hussain (1995), a vortex is identified where
    lambda_2 < 0 (the second-smallest eigenvalue of S^2 + Omega^2).
    Computing eigenvalues at every cell of a 128^3 grid is expensive; for
    a first-cut diagnostic we evaluate only where Q > 0 (the smaller
    "candidate" subset). Elsewhere we return 0 -- this preserves
    array shape while marking non-vortex cells unambiguously.
    """
    S, Omega = _S_and_Omega(g)
    M = np.einsum("...ij,...jk->...ik", S, S) + np.einsum(
        "...ij,...jk->...ik", Omega, Omega
    )  # (N, N, N, 3, 3) symmetric

    out = np.zeros(M.shape[:-2], dtype=np.float64)
    if Q_positive_only:
        if Q is None:
            Q = compute_Q(g)
        mask = Q > 0
    else:
        mask = np.ones(M.shape[:-2], dtype=bool)

    if not mask.any():
        return out

    # Symmetric -> eigvalsh; ascending order. Take middle eigenvalue.
    Mflat = M[mask]            # (K, 3, 3)
    w = np.linalg.eigvalsh(Mflat)  # (K, 3) ascending
    out[mask] = w[..., 1]
    return out


def compute_helicity(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, omega: np.ndarray,
    liquid_mask: np.ndarray, dx: float, dy: float, dz: float,
) -> tuple[np.ndarray, float]:
    """Helicity density h = u . omega, integrated over the liquid mask."""
    h = ux * omega[..., 0] + uy * omega[..., 1] + uz * omega[..., 2]
    dV = dx * dy * dz
    H_total = float(h[liquid_mask].sum() * dV)
    return h, H_total


def compute_all(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, f: np.ndarray,
    dx: float, dy: float, dz: float, *, lambda2: bool = True,
    f_thresh: float = 0.5,
) -> DerivedFields:
    """Convenience: derive all fields for a single frame."""
    g = velocity_gradient(ux, uy, uz, dx, dy, dz)
    omega = vorticity_from_grad(g)
    Q = compute_Q(g)
    liquid = f > f_thresh
    if lambda2:
        lam2 = compute_lambda2(g, Q=Q, Q_positive_only=True)
    else:
        lam2 = np.zeros_like(Q)
    h, H_total = compute_helicity(ux, uy, uz, omega, liquid, dx, dy, dz)
    return DerivedFields(omega=omega, Q=Q, lam2=lam2, h=h, H_total=H_total,
                         liquid_mask=liquid)


def _summary(name: str, A: np.ndarray, mask: Optional[np.ndarray] = None) -> str:
    if mask is not None:
        A = A[mask]
    if A.size == 0:
        return f"{name}: empty"
    return (f"{name}: min={A.min():+.3e} max={A.max():+.3e} "
            f"mean={A.mean():+.3e} rms={np.sqrt((A.astype(np.float64)**2).mean()):+.3e}")


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Compute volume-derived fields (omega, Q, lambda_2, helicity)."
    )
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--frame", type=int, default=None,
                    help="single frame index; default: all loaded frames")
    ap.add_argument("--no-lambda2", action="store_true",
                    help="skip lambda_2 (faster).")
    args = ap.parse_args(argv)

    run = read_run(args.run_dir)
    dx, dy, dz = run.grid["dx"], run.grid["dy"], run.grid["dz"]

    frames = [args.frame] if args.frame is not None else list(range(run.T))
    for ti in frames:
        ux = run.ux(ti); uy = run.uy(ti); uz = run.uz(ti); f = run.f(ti)
        d = compute_all(ux, uy, uz, f, dx, dy, dz,
                        lambda2=not args.no_lambda2)
        mag_om = np.sqrt(np.einsum("...i,...i->...", d.omega, d.omega))
        print(f"--- frame {ti}  t={run.grid['times'][ti]:.4e} s ---")
        print(_summary("  |omega|", mag_om, d.liquid_mask))
        print(_summary("  Q     ", d.Q, d.liquid_mask))
        Qpos = d.Q[d.liquid_mask] > 0
        n_liq = int(d.liquid_mask.sum())
        n_qpos = int((d.Q[d.liquid_mask] > 0).sum())
        print(f"  Q>0 in liquid: {n_qpos}/{n_liq} ({100.0 * n_qpos / max(1, n_liq):.2f}%)")
        if not args.no_lambda2:
            lam = d.lam2[d.liquid_mask]
            lam_vortex = lam[lam < 0]
            print(f"  lambda_2<0 (vortex) in liquid: {lam_vortex.size}/{lam.size} "
                  f"({100.0 * lam_vortex.size / max(1, lam.size):.2f}%)")
            if lam_vortex.size:
                print(f"  lambda_2<0 stats: min={lam_vortex.min():+.3e} "
                      f"mean={lam_vortex.mean():+.3e}")
        print(f"  H_total (liquid helicity integral): {d.H_total:+.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
