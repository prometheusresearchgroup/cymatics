#!/usr/bin/env python3
"""Aggregate surface_v2.json per-observable PASS rates per condition/regime.
Usage: python aggregate_surface_results.py <dir_of_jsons> <regime_label>"""
import json, glob, sys
from collections import defaultdict, Counter

OBS = ["O_A_dominant_mode", "O_B_recursive_trinality", "O_C_f120_rocking",
       "O_D_symmetry_order", "O_E_oam_pattern"]


def cond(name):  # dual_3d_A_s2 -> A
    return name.split("_")[2]


def main(d, label):
    files = sorted(glob.glob(f"{d}/*.json"))
    by_cond = defaultdict(list)
    for f in files:
        j = json.load(open(f))
        name = f.split("/")[-1][:-5]
        verds = {o["name"]: o["verdict"] for o in j["observable_results"]}
        by_cond[cond(name)].append((name, j["pass_count"], j["overall_verdict"], verds))
    print(f"\n=== {label} SURFACE (v2 pump-projected; vocab tuned to 4D regime) ===")
    obs_pass = Counter()
    n = 0
    for c in "ABCDE":
        rows = by_cond.get(c, [])
        if not rows:
            continue
        print(f"\n cond {c}  (n={len(rows)})")
        for name, pc, ov, verds in rows:
            flags = " ".join(f"{o.split('_')[0]}:{'P' if verds.get(o)=='PASS' else '.'}" for o in OBS)
            print(f"   {name:14} {pc}/5  {flags}   {ov.split('(')[0].strip()}")
            for o in OBS:
                if verds.get(o) == "PASS":
                    obs_pass[o] += 1
            n += 1
    print(f"\n per-observable PASS rate across {n} runs:")
    for o in OBS:
        print(f"   {o:24} {obs_pass[o]}/{n} = {obs_pass[o]/n:.2f}" if n else o)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
