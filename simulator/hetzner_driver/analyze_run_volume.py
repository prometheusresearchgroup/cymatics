#!/usr/bin/env python3
"""
analyze_run_volume.py -- Production per-run volume analyzer (TLT-CYM-DUAL-VOL-001).

Processes ONE BASILISK volume_dump run directory through the validated
volume pipeline (read_volume -> volume_derived_fields -> vortex_cores ->
vortex_tracking -> cipher_overlay_volume) and writes a COMPACT JSON summary
holding the pre-registered internal-volume observables V_A..V_D. The summary
is a few KB, so the ~5 GB/run field data never leaves the box.

Observables (pre-reg section 3.2):
  V_A vorticity field      : |omega| max/rms per frame; Q>0 cell fraction.
  V_B core arrangement     : azimuthal m_dom of circulation-weighted cores
                             (delegated to cipher_overlay_volume) + vocab verdict.
  V_C volume helicity       : H_total per frame; net sign stability (the bulk
                             chirality discriminator vs drive-coupled surface).
  V_D network dynamics      : vortex-core tracks + merge/split/migrate events.

Usage:
    python analyze_run_volume.py <run_dir> --regime {3d,4d} [--out summary.json]
                                 [--q-frac 0.05] [--min-cells 4]

Discipline anchors: [Test Description First], [Outcome Agnostic], [Let the Data Speak].
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_volume import read_run                       # noqa: E402
from volume_derived_fields import compute_all          # noqa: E402
from vortex_cores import detect_cores_run              # noqa: E402
from vortex_tracking import track_cores                # noqa: E402
from cipher_overlay_volume import cipher_read_volume   # noqa: E402


def analyze(run_dir: Path, regime: str, q_frac: float, min_cells: int) -> dict:
    run = read_run(run_dir, verbose=False)
    dx, dy, dz = run.grid["dx"], run.grid["dy"], run.grid["dz"]
    R = float(run.grid["x_max"])

    # ---- V_A vorticity + V_C helicity (single compute_all per frame) ----
    va_omega_max, va_omega_rms, va_qpos_frac, va_qmax = [], [], [], []
    vc_H_total, vc_H_density_absmean = [], []
    bulk_chirality = []  # volume-weighted sign of omega_y over liquid
    for ti in range(run.T):
        d = compute_all(run.ux(ti), run.uy(ti), run.uz(ti), run.f(ti),
                        dx, dy, dz, lambda2=False)
        liq = d.liquid_mask
        nliq = int(liq.sum())
        mag = np.sqrt(np.einsum("...i,...i->...", d.omega, d.omega))
        va_omega_max.append(float(mag[liq].max()) if nliq else 0.0)
        va_omega_rms.append(float(np.sqrt((mag[liq] ** 2).mean())) if nliq else 0.0)
        va_qpos_frac.append(float((d.Q[liq] > 0).sum() / nliq) if nliq else 0.0)
        va_qmax.append(float(d.Q[liq].max()) if nliq else 0.0)
        vc_H_total.append(float(d.H_total))
        vc_H_density_absmean.append(float(np.abs(d.h[liq]).mean()) if nliq else 0.0)
        oy = d.omega[..., 1]
        bulk_chirality.append(float(np.sign(oy[liq]).mean()) if nliq else 0.0)

    # ---- V_B core arrangement (delegated, validated path) ----
    per_frame = detect_cores_run(run, q_frac=q_frac, min_cells=min_cells,
                                 verbose=False)
    rd = cipher_read_volume(per_frame, regime=regime)
    n_cores_per_frame = [len(fr.get("cores", [])) for fr in per_frame]
    # volume-weighted chirality from detected cores (cleaner than full-field sign)
    core_chirality = []
    for fr in per_frame:
        cs = fr.get("cores", [])
        if not cs:
            core_chirality.append(0.0)
            continue
        wsum = sum(c["volume_phys"] for c in cs)
        sgn = sum(c["sign_omega_y"] * c["volume_phys"] for c in cs)
        core_chirality.append(float(sgn / wsum) if wsum else 0.0)

    # ---- V_D network dynamics ----
    tracks, events = track_cores(per_frame, max_dist=0.25 * R)
    track_lengths = [len(v) for v in tracks.values()]
    event_kinds = Counter(ev.get("kind") for ev in events)

    H = np.array(vc_H_total)
    # net helicity sign stability: fraction of frames sharing the dominant sign
    nz = H[np.abs(H) > 0]
    if nz.size:
        dom_sign = 1 if (nz > 0).sum() >= (nz < 0).sum() else -1
        H_sign_stability = float((np.sign(nz) == dom_sign).mean())
    else:
        dom_sign, H_sign_stability = 0, 0.0

    return {
        "run_name": run_dir.name,
        "regime": regime,
        "n_frames": run.T,
        "grid_n": run.n,
        "R": R,
        "params": {"q_frac": q_frac, "min_cells": min_cells, "dx": dx},
        # V_A
        "V_A": {
            "omega_max_per_frame": va_omega_max,
            "omega_rms_per_frame": va_omega_rms,
            "Qpos_frac_per_frame": va_qpos_frac,
            "Q_max_per_frame": va_qmax,
            "omega_max_overall": float(np.max(va_omega_max)),
            "omega_rms_late_mean": float(np.mean(va_omega_rms[len(va_omega_rms)//2:])),
            "Qpos_frac_late_mean": float(np.mean(va_qpos_frac[len(va_qpos_frac)//2:])),
        },
        # V_B
        "V_B": {
            "m_dom_aggregate": rd["m_dom_aggregate"],
            "m_dom_mode_per_frame": rd["m_dom_mode_per_frame"],
            "per_frame_m_dom_hist": rd["per_frame_m_dom_hist"],
            "regime_vocab": rd["regime_vocab"],
            "verdict": rd["verdict"],
            "n_frames_with_cores": rd["n_frames_with_cores"],
            "n_cores_per_frame": n_cores_per_frame,
            "aggregate_Cm": rd["aggregate_Cm"],
        },
        # V_C
        "V_C": {
            "H_total_per_frame": vc_H_total,
            "H_density_absmean_per_frame": vc_H_density_absmean,
            "H_total_mean": float(H.mean()),
            "H_total_std": float(H.std()),
            "H_dominant_sign": dom_sign,
            "H_sign_stability": H_sign_stability,
            "bulk_chirality_per_frame": bulk_chirality,
            "core_chirality_per_frame": core_chirality,
        },
        # V_D
        "V_D": {
            "n_tracks": len(tracks),
            "n_events": len(events),
            "event_kinds": dict(event_kinds),
            "track_length_max": int(max(track_lengths)) if track_lengths else 0,
            "track_length_mean": float(np.mean(track_lengths)) if track_lengths else 0.0,
            "n_tracks_len_ge3": int(sum(1 for L in track_lengths if L >= 3)),
            "mean_cores_per_frame": float(np.mean(n_cores_per_frame)),
        },
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--regime", choices=["3d", "4d"], required=True)
    ap.add_argument("--q-frac", type=float, default=0.05)
    ap.add_argument("--min-cells", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if not (args.run_dir / "vol_meta.txt").exists():
        raise SystemExit(f"{args.run_dir} lacks vol_meta.txt")

    summary = analyze(args.run_dir, args.regime, args.q_frac, args.min_cells)
    out = args.out or (args.run_dir / "volume_analysis.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    va, vb, vc, vd = summary["V_A"], summary["V_B"], summary["V_C"], summary["V_D"]
    print(f"[{summary['run_name']}] regime={summary['regime']} "
          f"frames={summary['n_frames']}")
    print(f"  V_A |om|_max={va['omega_max_overall']:.2f} "
          f"Qpos_frac_late={va['Qpos_frac_late_mean']:.4f}")
    print(f"  V_B m_dom_agg={vb['m_dom_aggregate']} mode={vb['m_dom_mode_per_frame']} "
          f"vocab={vb['regime_vocab']} verdict={vb['verdict']}")
    print(f"  V_C H_mean={vc['H_total_mean']:+.3e} sign={vc['H_dominant_sign']} "
          f"stability={vc['H_sign_stability']:.2f}")
    print(f"  V_D tracks={vd['n_tracks']} events={vd['event_kinds']} "
          f"mean_cores/frame={vd['mean_cores_per_frame']:.1f}")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
