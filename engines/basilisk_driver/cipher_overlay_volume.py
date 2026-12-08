#!/usr/bin/env python3
"""
cipher_overlay_volume.py -- First-cut cipher reading on internal volume structure.

Reads the cipher on the INTERNAL flow's spatial-arrangement of vortex
cores (rather than on the eta surface). This is intentionally a coarse
first cut: we project each detected vortex core's centroid to (r, theta)
cylindrical coords, then FFT a *circulation-weighted angular distribution*
to extract the dominant N-fold symmetry of the core arrangement.

Per-frame readout
-----------------
1. Detect cores with the standard threshold (q_frac default).
2. For each core in the liquid bulk, compute (r, theta) from its 3D
   centroid (z axis is the vessel z, y is gravity-aligned).
3. Build a histogram H(theta) on N_theta=72 bins (5 degrees / bin)
   weighted by the absolute circulation surrogate |omega_y| * volume
   per core.
4. FFT H(theta) -> |c_m| for m=0..N_theta/2.
5. Dominant angular mode m_dom = argmax(|c_m|) over m >= 1.

Aggregate across the run
------------------------
* Histogram of m_dom across frames.
* Cross-frame dominant m (mode of the per-frame dominants).
* Weighted average |c_m| spectrum (mass-weighted by per-frame total
  circulation).

Pre-registered comparison
-------------------------
3D regime (pentagonal / K-nacci): expect 3- or 5-fold flavor.
4D regime (24-cell / isoclinic):  expect 2-/3-/4-fold flavor.

The "regime" hint is supplied via --regime 3d|4d; the script reports
PASS / FAIL / OFF_VOCAB against the corresponding expectation. This is
an OBSERVATION reading, not a cipher pass/fail predicate; it documents
which side of the vocabulary the run lands on.

CLI:
    python cipher_overlay_volume.py <run_dir> [--regime 3d|4d|none]
                                              [--q-frac 0.05]
                                              [--out cipher_vol.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from read_volume import read_run
    from vortex_cores import detect_cores_run
except ImportError:
    from .read_volume import read_run  # type: ignore
    from .vortex_cores import detect_cores_run  # type: ignore


__all__ = ["azimuthal_spectrum", "cipher_read_volume"]


REGIME_VOCAB = {
    "3d": {3, 5},                # pentagonal / K-nacci primary
    "4d": {2, 3, 4},             # 24-cell / isoclinic primary
    "none": set(),
}


def azimuthal_spectrum(
    cores: list[dict], *, n_bins: int = 72,
    weight_kind: str = "circulation",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Histogram cores in theta, return |c_m| spectrum.

    weight_kind:
      'circulation' : |omega_y| * volume_phys (vertical-axis circulation proxy)
      'omega_mag'   : mean_omega_mag * volume_phys
      'count'       : 1 per core
    Returns
      bins (N_bins,), Cm magnitudes (N_bins//2 + 1,), dominant m (>=1).
    """
    if not cores:
        bins = np.zeros(n_bins, dtype=np.float64)
        return bins, np.zeros(n_bins // 2 + 1, dtype=np.float64), 0

    theta = np.array([c["centroid_theta"] for c in cores])
    if weight_kind == "circulation":
        w = np.array([abs(c["mean_omega_xyz"][1]) * c["volume_phys"] for c in cores])
    elif weight_kind == "omega_mag":
        w = np.array([c["mean_omega_mag"] * c["volume_phys"] for c in cores])
    else:
        w = np.ones(len(cores))
    if not np.isfinite(w).any() or w.sum() == 0:
        w = np.ones_like(w)

    # Histogram on [-pi, pi].
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    H, _ = np.histogram(theta, bins=edges, weights=w)
    # FFT magnitude (drop DC mean from m_dom search).
    F = np.fft.rfft(H)
    Cm = np.abs(F)
    if Cm.size > 1:
        m_dom = int(1 + np.argmax(Cm[1:]))
    else:
        m_dom = 0
    return H, Cm, m_dom


def cipher_read_volume(per_frame: list[dict], *, regime: str = "none",
                       n_bins: int = 72,
                       weight_kind: str = "circulation") -> dict:
    """Aggregate per-frame azimuthal spectra into a cipher reading."""
    per_frame_records = []
    aggregate_Cm = np.zeros(n_bins // 2 + 1, dtype=np.float64)
    aggregate_w = 0.0
    m_doms: list[int] = []
    for fr in per_frame:
        cores = fr.get("cores", [])
        H, Cm, m_dom = azimuthal_spectrum(cores, n_bins=n_bins,
                                          weight_kind=weight_kind)
        w_frame = float(np.sum(H))
        if w_frame > 0:
            aggregate_Cm += Cm * w_frame
            aggregate_w += w_frame
            m_doms.append(m_dom)
        per_frame_records.append({
            "frame_idx": fr.get("frame_idx"),
            "t_seconds": fr.get("t_seconds"),
            "n_cores": len(cores),
            "Cm": Cm.tolist(),
            "m_dom": m_dom,
            "circulation_total": w_frame,
        })

    if aggregate_w > 0:
        agg_Cm = aggregate_Cm / aggregate_w
    else:
        agg_Cm = aggregate_Cm
    # Cross-frame dominant m: weighted-average spectrum's peak (m >= 1).
    if agg_Cm.size > 1:
        m_dom_agg = int(1 + np.argmax(agg_Cm[1:]))
    else:
        m_dom_agg = 0
    # Mode of per-frame dominants (only frames with circulation > 0).
    if m_doms:
        counter = Counter(m_doms)
        m_dom_mode, _ = counter.most_common(1)[0]
        per_frame_dom_hist = dict(counter)
    else:
        m_dom_mode = 0
        per_frame_dom_hist = {}

    vocab = REGIME_VOCAB.get(regime.lower(), set())
    in_vocab_agg = m_dom_agg in vocab if vocab else None
    in_vocab_mode = m_dom_mode in vocab if vocab else None
    if vocab:
        if in_vocab_agg and in_vocab_mode:
            verdict = "IN_VOCAB"
        elif in_vocab_agg or in_vocab_mode:
            verdict = "PARTIAL_IN_VOCAB"
        else:
            verdict = "OFF_VOCAB"
    else:
        verdict = "NO_REGIME_REFERENCE"

    return {
        "regime": regime,
        "regime_vocab": sorted(vocab),
        "weight_kind": weight_kind,
        "n_bins": n_bins,
        "n_frames_with_cores": len(m_doms),
        "m_dom_aggregate": m_dom_agg,
        "m_dom_mode_per_frame": m_dom_mode,
        "per_frame_m_dom_hist": per_frame_dom_hist,
        "aggregate_Cm": agg_Cm.tolist(),
        "verdict": verdict,
        "per_frame": per_frame_records,
    }


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Cipher overlay on volume vortex cores.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--regime", choices=["3d", "4d", "none"], default="none")
    ap.add_argument("--q-frac", type=float, default=0.05)
    ap.add_argument("--q-abs", type=float, default=0.0)
    ap.add_argument("--min-cells", type=int, default=4)
    ap.add_argument("--n-bins", type=int, default=72)
    ap.add_argument("--weight", choices=["circulation", "omega_mag", "count"],
                    default="circulation")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    run = read_run(args.run_dir, verbose=args.verbose)
    per_frame = detect_cores_run(run, q_frac=args.q_frac, q_abs=args.q_abs,
                                 min_cells=args.min_cells,
                                 verbose=args.verbose)
    rd = cipher_read_volume(per_frame, regime=args.regime, n_bins=args.n_bins,
                            weight_kind=args.weight)

    print(f"regime={rd['regime']} vocab={rd['regime_vocab']} "
          f"weight={rd['weight_kind']}")
    print(f"frames_with_cores: {rd['n_frames_with_cores']}")
    print(f"m_dom_aggregate (cross-frame weighted): {rd['m_dom_aggregate']}")
    print(f"m_dom_mode_per_frame: {rd['m_dom_mode_per_frame']}")
    print(f"per_frame_m_dom_hist: {rd['per_frame_m_dom_hist']}")
    print(f"VERDICT: {rd['verdict']}")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rd, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
