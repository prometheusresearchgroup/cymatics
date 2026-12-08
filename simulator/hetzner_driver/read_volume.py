#!/usr/bin/env python3
"""
read_volume.py -- Volume binary loader for the BASILISK Faraday volume_dump.

The Faraday engine (`run_faraday.py`, `event volume_dump`) writes per-frame
`vol-NNNNN.bin` files holding (u.x, u.y, u.z, f) on a regular N x N x N
Cartesian grid covering the liquid box. Grid extents are recorded once in
`vol_meta.txt`; per-frame physical times go to `vol_times.dat`.

This module reads a complete run directory and returns the stacked (T, N, N, N, 4)
array plus a grid metadata dict (cell-centered x, y, z coordinates, dx/dy/dz,
times per frame).

Binary layout (from `run_faraday.py` _C_TEMPLATE_3D volume_dump):
    loop ix (outer) -> iy (mid) -> iz (inner); 4 doubles per cell in order
    (ux, uy, uz, f). C order matches numpy reshape((N, N, N, 4)).

Coordinate convention (cell centers, matches the engine):
    x = x_min + (x_max - x_min) * (i + 0.5) / N    for i in [0, N)
    y = y_min + (y_max - y_min) * (j + 0.5) / N    for j in [0, N)
    z = z_min + (z_max - z_min) * (k + 0.5) / N    for k in [0, N)

CLI:
    python read_volume.py <run_dir> [--frames k0:k1] [--lazy]

Discipline anchors: [Test Description First], [Outcome Agnostic].
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


__all__ = ["VolumeRun", "read_meta", "read_times", "read_frame", "read_run"]


@dataclass
class VolumeRun:
    """In-memory representation of a single run's volume series."""

    data: np.ndarray  # (T, N, N, N, 4) float64; channels = (ux, uy, uz, f)
    grid: dict        # see read_meta + adds dx, dy, dz, x, y, z, times, frame_idx
    run_dir: Path

    @property
    def n(self) -> int:
        return int(self.grid["grid_n"])

    @property
    def T(self) -> int:
        return int(self.data.shape[0])

    def ux(self, t: int) -> np.ndarray: return self.data[t, ..., 0]
    def uy(self, t: int) -> np.ndarray: return self.data[t, ..., 1]
    def uz(self, t: int) -> np.ndarray: return self.data[t, ..., 2]
    def f(self,  t: int) -> np.ndarray: return self.data[t, ..., 3]


def read_meta(run_dir: Path) -> dict:
    """Parse vol_meta.txt into a dict + add derived cell-center coord arrays."""
    meta_path = Path(run_dir) / "vol_meta.txt"
    if not meta_path.exists():
        raise FileNotFoundError(f"vol_meta.txt not found in {run_dir}")
    meta: dict = {}
    with open(meta_path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            key = parts[0]
            val = parts[1] if len(parts) > 1 else ""
            meta[key] = val
    # Type-coerce known keys.
    meta["grid_n"] = int(meta["grid_n"])
    for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
        meta[k] = float(meta[k])
    # Cell-center coordinate arrays (match engine convention).
    n = meta["grid_n"]
    def centers(lo: float, hi: float, n: int) -> np.ndarray:
        return lo + (hi - lo) * (np.arange(n) + 0.5) / n
    meta["x"] = centers(meta["x_min"], meta["x_max"], n)
    meta["y"] = centers(meta["y_min"], meta["y_max"], n)
    meta["z"] = centers(meta["z_min"], meta["z_max"], n)
    meta["dx"] = (meta["x_max"] - meta["x_min"]) / n
    meta["dy"] = (meta["y_max"] - meta["y_min"]) / n
    meta["dz"] = (meta["z_max"] - meta["z_min"]) / n
    # dtype assertion -- only float64 is supported here.
    if meta.get("dtype", "float64") != "float64":
        raise ValueError(f"unsupported dtype {meta.get('dtype')!r}; expected float64")
    return meta


def read_times(run_dir: Path) -> np.ndarray:
    """Return (frame_idx, t_seconds) as an (T, 2) array; if missing, return empty."""
    p = Path(run_dir) / "vol_times.dat"
    if not p.exists():
        return np.zeros((0, 2), dtype=np.float64)
    rows = []
    with open(p) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            rows.append((int(parts[0]), float(parts[1])))
    return np.array(rows, dtype=np.float64) if rows else np.zeros((0, 2), dtype=np.float64)


def read_frame(run_dir: Path, frame_idx: int, n: int) -> np.ndarray:
    """Read a single vol-NNNNN.bin file as (N, N, N, 4) float64."""
    p = Path(run_dir) / f"vol-{frame_idx:05d}.bin"
    if not p.exists():
        raise FileNotFoundError(p)
    expected = n * n * n * 4 * 8
    sz = p.stat().st_size
    if sz != expected:
        raise ValueError(
            f"vol-{frame_idx:05d}.bin size {sz} != expected {expected} "
            f"(N={n}, 4 fields, float64)"
        )
    arr = np.fromfile(p, dtype=np.float64).reshape(n, n, n, 4)
    return arr


def discover_frames(run_dir: Path) -> list[int]:
    """Return sorted list of available frame indices from vol-NNNNN.bin files."""
    paths = sorted(Path(run_dir).glob("vol-*.bin"))
    idxs = []
    for p in paths:
        try:
            idxs.append(int(p.stem.split("-", 1)[1]))
        except (ValueError, IndexError):
            continue
    return sorted(set(idxs))


def read_run(
    run_dir: Path | str,
    *,
    frames: Optional[tuple[int, int]] = None,
    verbose: bool = False,
) -> VolumeRun:
    """Load a complete run.

    Parameters
    ----------
    run_dir : path
    frames : (start, stop) inclusive-exclusive frame slice (optional).
    verbose : print per-frame progress to stderr.

    Returns
    -------
    VolumeRun with .data shape (T, N, N, N, 4) and .grid populated.
    """
    run_dir = Path(run_dir)
    meta = read_meta(run_dir)
    n = meta["grid_n"]
    available = discover_frames(run_dir)
    if not available:
        raise RuntimeError(f"no vol-*.bin files found in {run_dir}")
    if frames is not None:
        f0, f1 = frames
        sel = [i for i in available if f0 <= i < f1]
    else:
        sel = available
    if not sel:
        raise RuntimeError(f"no frames selected from available {available}")

    times_full = read_times(run_dir)
    if times_full.size:
        time_lookup = {int(r[0]): float(r[1]) for r in times_full}
    else:
        time_lookup = {i: float("nan") for i in sel}

    T = len(sel)
    out = np.empty((T, n, n, n, 4), dtype=np.float64)
    times = np.empty(T, dtype=np.float64)
    for ti, fi in enumerate(sel):
        if verbose:
            print(f"[read_volume] frame {fi} -> slot {ti}", file=sys.stderr)
        out[ti] = read_frame(run_dir, fi, n)
        times[ti] = time_lookup.get(fi, float("nan"))

    grid = dict(meta)
    grid["times"] = times
    grid["frame_idx"] = np.array(sel, dtype=np.int64)
    return VolumeRun(data=out, grid=grid, run_dir=run_dir)


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Load a BASILISK volume_dump run.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--frames", type=str, default=None,
                    help="frame slice K0:K1 (inclusive K0, exclusive K1)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    frames = None
    if args.frames:
        a, b = args.frames.split(":")
        frames = (int(a), int(b))
    run = read_run(args.run_dir, frames=frames, verbose=args.verbose)
    n = run.n
    print(f"run_dir   : {run.run_dir}")
    print(f"grid_n    : {n}")
    print(f"frames    : {run.T}  (indices {run.grid['frame_idx'].tolist()})")
    print(f"times[s]  : {run.grid['times']}")
    print(f"x range   : [{run.grid['x_min']:+.4e}, {run.grid['x_max']:+.4e}]  dx={run.grid['dx']:.4e}")
    print(f"y range   : [{run.grid['y_min']:+.4e}, {run.grid['y_max']:+.4e}]  dy={run.grid['dy']:.4e}")
    print(f"z range   : [{run.grid['z_min']:+.4e}, {run.grid['z_max']:+.4e}]  dz={run.grid['dz']:.4e}")
    print(f"data.shape: {run.data.shape}  dtype={run.data.dtype}")
    for ti in range(run.T):
        ux = run.ux(ti); uy = run.uy(ti); uz = run.uz(ti); f = run.f(ti)
        liq = f > 0.5
        print(
            f"  t={ti:02d}: |u|_max={np.sqrt(ux**2+uy**2+uz**2).max():.3e} "
            f"liquid_cells={liq.sum():d} f_in_[0,1]={float(f.min()):.3f}..{float(f.max()):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
