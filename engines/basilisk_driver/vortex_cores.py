#!/usr/bin/env python3
"""
vortex_cores.py -- Per-frame vortex-core detection.

A vortex core is detected as a connected component of cells satisfying
Q > Q_threshold within the liquid (f > 0.5). Q_threshold defaults to a
*fraction of the per-frame Q max* (auto-adaptive) so the detector is
amplitude-agnostic across the smoke and production regimes; an
absolute floor may also be passed.

For each core we record:
  * centroid in physical coords (x, y, z),
  * cell count (proxy for core volume in cell units),
  * volume in physical units (cells * dx*dy*dz),
  * max Q within the core,
  * mean vorticity vector (omega_x, omega_y, omega_z) over the core,
  * |omega|_mean,
  * sign(omega_y) -- the drive is vertical (gravity along y per the
    engine's coord convention), so omega_y is the dominant rotation axis
    and its sign captures the chirality of the core.

Output: a JSON-serializable list of dicts per frame.

CLI:
    python vortex_cores.py <run_dir> [--q-frac 0.05] [--q-abs 0.0]
                                     [--out cores.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

try:
    from read_volume import read_run
    from volume_derived_fields import compute_all
except ImportError:
    from .read_volume import read_run  # type: ignore
    from .volume_derived_fields import compute_all  # type: ignore


__all__ = ["detect_cores_frame", "detect_cores_run"]


def _threshold(Q: np.ndarray, liquid_mask: np.ndarray, q_frac: float,
               q_abs: float) -> float:
    """Q threshold: max(q_frac * Q_max_in_liquid, q_abs). Guards empty masks."""
    if liquid_mask.any():
        qmax = float(np.nanmax(Q[liquid_mask])) if (Q[liquid_mask].size) else 0.0
    else:
        qmax = float(np.nanmax(Q))
    if not np.isfinite(qmax) or qmax <= 0:
        qmax = 0.0
    return max(q_frac * qmax, q_abs)


def detect_cores_frame(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, f: np.ndarray,
    *, x: np.ndarray, y: np.ndarray, z: np.ndarray,
    dx: float, dy: float, dz: float,
    q_frac: float = 0.05, q_abs: float = 0.0,
    min_cells: int = 4, f_thresh: float = 0.5,
    structure: Optional[np.ndarray] = None,
) -> dict:
    """Detect vortex cores in a single frame.

    Returns dict with `cores` (list of dicts) + diagnostics.
    """
    derived = compute_all(ux, uy, uz, f, dx, dy, dz, lambda2=False,
                          f_thresh=f_thresh)
    Q = derived.Q
    omega = derived.omega
    liquid = derived.liquid_mask
    thr = _threshold(Q, liquid, q_frac, q_abs)
    candidate = (Q > thr) & liquid
    if structure is None:
        # 6-connectivity in 3D (faces only). Use rank-3 ones for 26-conn.
        structure = ndi.generate_binary_structure(3, 1)
    labels, n_lab = ndi.label(candidate, structure=structure)

    cores: list[dict] = []
    if n_lab == 0:
        return {
            "q_threshold": thr, "n_components": 0, "cores": cores,
            "Q_max_liquid": float(np.nanmax(Q[liquid])) if liquid.any() else 0.0,
            "liquid_cells": int(liquid.sum()),
        }

    # Pre-compute coordinate arrays for centroid integration.
    X3, Y3, Z3 = np.meshgrid(x, y, z, indexing="ij")

    flat_lab = labels.ravel()
    for lab in range(1, n_lab + 1):
        mask = labels == lab
        n_cells = int(mask.sum())
        if n_cells < min_cells:
            continue
        wx = X3[mask]; wy = Y3[mask]; wz = Z3[mask]
        cx = float(wx.mean()); cy_ = float(wy.mean()); cz = float(wz.mean())
        ox = omega[..., 0][mask]
        oy = omega[..., 1][mask]
        oz = omega[..., 2][mask]
        ox_m = float(ox.mean()); oy_m = float(oy.mean()); oz_m = float(oz.mean())
        om_mag = float(np.sqrt(ox_m**2 + oy_m**2 + oz_m**2))
        qmx = float(Q[mask].max())
        # Cylindrical proxies for cipher overlay.
        r = float(np.sqrt(cx * cx + cz * cz))
        theta = float(np.arctan2(cz, cx))
        cores.append({
            "label": int(lab),
            "n_cells": n_cells,
            "volume_phys": float(n_cells * dx * dy * dz),
            "centroid_xyz": [cx, cy_, cz],
            "centroid_r": r,
            "centroid_theta": theta,
            "max_Q": qmx,
            "mean_omega_xyz": [ox_m, oy_m, oz_m],
            "mean_omega_mag": om_mag,
            "sign_omega_y": int(np.sign(oy_m)) if oy_m != 0.0 else 0,
        })

    # Sort by max_Q descending so dominant cores come first.
    cores.sort(key=lambda c: -c["max_Q"])
    return {
        "q_threshold": thr,
        "n_components": int(n_lab),
        "n_cores_after_filter": len(cores),
        "Q_max_liquid": float(np.nanmax(Q[liquid])) if liquid.any() else 0.0,
        "liquid_cells": int(liquid.sum()),
        "cores": cores,
    }


def detect_cores_run(run, *, q_frac: float = 0.05, q_abs: float = 0.0,
                     min_cells: int = 4, f_thresh: float = 0.5,
                     verbose: bool = False) -> list[dict]:
    """Run detector over all frames; return list of per-frame results."""
    out = []
    dx, dy, dz = run.grid["dx"], run.grid["dy"], run.grid["dz"]
    x, y, z = run.grid["x"], run.grid["y"], run.grid["z"]
    for ti in range(run.T):
        if verbose:
            print(f"[vortex_cores] frame {ti}/{run.T - 1}", file=sys.stderr)
        rec = detect_cores_frame(
            run.ux(ti), run.uy(ti), run.uz(ti), run.f(ti),
            x=x, y=y, z=z, dx=dx, dy=dy, dz=dz,
            q_frac=q_frac, q_abs=q_abs, min_cells=min_cells, f_thresh=f_thresh,
        )
        rec["frame_idx"] = int(run.grid["frame_idx"][ti])
        rec["t_seconds"] = float(run.grid["times"][ti])
        out.append(rec)
    return out


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Detect vortex cores per frame.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--q-frac", type=float, default=0.05,
                    help="threshold as fraction of per-frame Q max (default 0.05).")
    ap.add_argument("--q-abs", type=float, default=0.0,
                    help="absolute Q floor (default 0).")
    ap.add_argument("--min-cells", type=int, default=4,
                    help="discard components smaller than this many cells.")
    ap.add_argument("--out", type=Path, default=None,
                    help="write per-frame results JSON here.")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    run = read_run(args.run_dir, verbose=args.verbose)
    res = detect_cores_run(run, q_frac=args.q_frac, q_abs=args.q_abs,
                           min_cells=args.min_cells, verbose=args.verbose)

    for r in res:
        print(f"frame {r['frame_idx']} t={r['t_seconds']:.4e}: "
              f"Q_thr={r['q_threshold']:.3e} comps={r['n_components']} "
              f"cores={r.get('n_cores_after_filter', 0)} liq={r['liquid_cells']}")
        for c in r["cores"][:5]:
            print(f"  core L={c['label']} cells={c['n_cells']} "
                  f"xyz=({c['centroid_xyz'][0]:+.3e}, "
                  f"{c['centroid_xyz'][1]:+.3e}, "
                  f"{c['centroid_xyz'][2]:+.3e}) "
                  f"maxQ={c['max_Q']:.3e} "
                  f"sgn(om_y)={c['sign_omega_y']:+d}")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
