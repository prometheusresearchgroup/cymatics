#!/usr/bin/env python3
"""
aggregate_volume_results.py -- Aggregate per-run volume_analysis.json into a
cross-condition / cross-regime report for TLT-CYM-DUAL-VOL-001.

Reads all dual_{3d,4d}_*.json summaries from a results dir laid out as
  <results>/3d/dual_3d_<COND>_s<k>.json
  <results>/4d/dual_4d_<COND>_s<k>.json

Produces:
  * Per-condition aggregates (mean +/- spread across the 3 seeds) for V_A..V_D.
  * V_B vocab-verdict tally per regime (the pre-reg observable with a vocab).
  * V_C helicity sign-stability + cross-seed sign consistency (bulk chirality).
  * V_E cross-regime contrast (FLAGGED: ml6 vs ml7 resolution confound).
  * Pre-reg expectation 1-5 scorecard (outcome-agnostic observations).

Usage: python aggregate_volume_results.py <results_dir> [--out report.json]
"""
from __future__ import annotations
import argparse, json, glob, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

CONDS = ["A", "B", "C", "D", "E"]


def load(results: Path) -> dict[str, list[dict]]:
    out = {"3d": [], "4d": []}
    for reg in ("3d", "4d"):
        for f in sorted(glob.glob(str(results / reg / f"dual_{reg}_*.json"))):
            try:
                out[reg].append(json.load(open(f)))
            except Exception as e:
                print(f"  !! failed {f}: {e}")
    return out


def cond_of(run_name: str) -> str:
    # dual_4d_A_s1 -> A
    return run_name.split("_")[2]


def msd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return (None, None)
    return (st.mean(xs), st.pstdev(xs) if len(xs) > 1 else 0.0)


def aggregate_regime(runs: list[dict]) -> dict:
    by_cond = defaultdict(list)
    for r in runs:
        by_cond[cond_of(r["run_name"])].append(r)
    rep = {}
    for c in CONDS:
        rs = by_cond.get(c, [])
        if not rs:
            continue
        om_mean, om_sd = msd([r["V_A"]["omega_max_overall"] for r in rs])
        q_mean, q_sd = msd([r["V_A"]["Qpos_frac_late_mean"] for r in rs])
        mdoms = [r["V_B"]["m_dom_aggregate"] for r in rs]
        verds = [r["V_B"]["verdict"] for r in rs]
        H_signs = [r["V_C"]["H_dominant_sign"] for r in rs]
        H_stab_mean, _ = msd([r["V_C"]["H_sign_stability"] for r in rs])
        cores_mean, cores_sd = msd([r["V_D"]["mean_cores_per_frame"] for r in rs])
        tracks_mean, _ = msd([r["V_D"]["n_tracks"] for r in rs])
        len3 = [r["V_D"]["n_tracks_len_ge3"] for r in rs]
        frames = [r["n_frames"] for r in rs]
        rep[c] = {
            "n_seeds": len(rs),
            "frames": frames,
            "partial": [f for f in frames if f < 81],
            "V_A_omega_max": [round(om_mean, 2), round(om_sd, 2)],
            "V_A_Qpos_frac_late": [round(q_mean, 4), round(q_sd, 4)],
            "V_B_m_dom_per_seed": mdoms,
            "V_B_m_dom_mode": Counter(mdoms).most_common(1)[0][0],
            "V_B_verdicts": verds,
            "V_B_vocab": rs[0]["V_B"]["regime_vocab"],
            "V_C_H_sign_per_seed": H_signs,
            "V_C_H_sign_consistent": len(set(H_signs)) == 1,
            "V_C_H_stability_mean": round(H_stab_mean, 3),
            "V_D_mean_cores": [round(cores_mean, 1), round(cores_sd, 1)],
            "V_D_mean_tracks": round(tracks_mean, 1),
            "V_D_tracks_len_ge3": len3,
        }
    return rep


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    data = load(args.results_dir)
    report = {"n_runs": {k: len(v) for k, v in data.items()},
              "RESOLUTION_CONFOUND": "3D ran at maxlevel 6, 4D at maxlevel 7 — "
              "V_E cross-regime contrast is CONFOUNDED; within-regime V_A-V_D valid.",
              "3d": aggregate_regime(data["3d"]),
              "4d": aggregate_regime(data["4d"])}

    # V_B vocab tally per regime
    for reg in ("3d", "4d"):
        tally = Counter()
        for r in data[reg]:
            tally[r["V_B"]["verdict"]] += 1
        report[f"{reg}_V_B_vocab_tally"] = dict(tally)

    # V_E cross-regime contrast (FLAGGED)
    report["V_E_cross_regime_FLAGGED_CONFOUNDED"] = {
        "note": "resolution differs (ml6 vs ml7); exploratory only",
        "mean_cores_3d_vs_4d": [
            round(st.mean([r["V_D"]["mean_cores_per_frame"] for r in data["3d"]]), 1) if data["3d"] else None,
            round(st.mean([r["V_D"]["mean_cores_per_frame"] for r in data["4d"]]), 1) if data["4d"] else None,
        ],
        "m_dom_3d_dist": dict(Counter(r["V_B"]["m_dom_aggregate"] for r in data["3d"])),
        "m_dom_4d_dist": dict(Counter(r["V_B"]["m_dom_aggregate"] for r in data["4d"])),
    }

    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(txt)
    # human summary
    print(f"runs: 3d={report['n_runs']['3d']}  4d={report['n_runs']['4d']}")
    for reg in ("4d", "3d"):
        print(f"\n=== {reg.upper()} regime  vocab={report[reg].get('A',{}).get('V_B_vocab')} "
              f"vocab_tally={report[f'{reg}_V_B_vocab_tally']} ===")
        print(f"{'cond':4} {'seeds':5} {'frames':12} {'om_max':>8} {'Qpos_lt':>8} "
              f"{'m_dom':>10} {'verdict':>16} {'Hsign':>10} {'cores':>10}")
        for c in CONDS:
            r = report[reg].get(c)
            if not r:
                continue
            print(f"{c:4} {r['n_seeds']:<5} {str(r['frames']):12} "
                  f"{r['V_A_omega_max'][0]:>8} {r['V_A_Qpos_frac_late'][0]:>8} "
                  f"{str(r['V_B_m_dom_per_seed']):>10} "
                  f"{Counter(r['V_B_verdicts']).most_common(1)[0][0]:>16} "
                  f"{str(r['V_C_H_sign_per_seed']):>10} "
                  f"{r['V_D_mean_cores'][0]:>10}")
    print(f"\nV_E (FLAGGED confound): mean cores 3d/4d = "
          f"{report['V_E_cross_regime_FLAGGED_CONFOUNDED']['mean_cores_3d_vs_4d']}")
    if args.out:
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))
