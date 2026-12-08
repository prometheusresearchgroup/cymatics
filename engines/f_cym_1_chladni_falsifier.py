#!/usr/bin/env python3
"""f_cym_1_chladni_falsifier.py — Falsifier F-CYM-1 (pre-registered in
cymatics_survey_2026-05-18.md Section 4).

Question
--------
Does cipher v12.5's CN<=6 branch (the 2D-substrate branch per the perspective
rule [[project_cipher_v12_perspective_91]]) predict, better than random, the
dominant rotational-symmetry / Fourier-mode structure of regular n-gon and
circular Chladni plates at their first ~6 eigenfrequencies?

Pre-registered acceptance
-------------------------
>= 80%  -> VALIDATED extension of cipher to 2D Chladni
70-80%  -> INTERMEDIATE
< 70%   -> OVERFIT / cipher-does-not-extend (HONEST_NEGATIVE)

Honesty discipline (per [[feedback_intellectual_honesty_first]])
-----------------------------------------------------------------
Plates are NOT in cipher's native (3D-cavity-archetype) domain.  They are 2D
substrate analogs.  The cipher's CN<=6 branch claims a 2D-substrate read; this
test checks whether that claim survives contact with the Chladni catalog.  A
clean negative is a useful boundary marker, not a refutation of the framework.

Catalog source
--------------
Lan et al. 2024, "Exploration of Resonant Modes for Circular and Polygonal
Chladni Plates," *Entropy* 26, 264 (PMC10969725).  Table 1 enumerates measured
resonant frequencies for ten plates: 24 cm and 18 cm circles, squares,
triangles; 14.5 cm and 9.5 cm pentagons; 12 cm and 9 cm hexagons.  Patterns
characterised by nodal-line count and the plate's geometric symmetry order
(circles: concentric rings + diametric lines, polygons: n-fold rotational).

We encode the observed dominant Fourier-mode set for each shape as the set
{n} where n is the plate's rotational order (n=4 for square => observed set
contains 2 from the (2,2) and (2,0) modes, also 4 from 4-fold harmonics;
n=3 triangle => 3; n=5 pentagon => 5; n=6 hexagon => 2, 3, 6).  For the
circular case, "n" is the diametric-line count m, which runs through
{0,1,2,3,...} in successive modes.

This encoding maps Chladni's empirical symmetry-class taxonomy onto the
cipher's {2,3,5,7,11,13} base set the way doc 51 maps 3D catalog harmonics.
We document the encoding explicitly so the reader can re-encode if they
disagree.

Outputs
-------
analyses/f_cym_1_chladni/
  summary.json
  per_plate.json
  run.log
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/root/rhetroiluso")
OUT_DIR = ROOT / "prometheus_research_group/geometric_wave_compute/analyses/f_cym_1_chladni"

# ---------------------------------------------------------------------------
# Cipher v12.5 rule (copied from cipher_v12_5_pilot_validation.py, unchanged)
# ---------------------------------------------------------------------------
SPHERICITY_THRESHOLD = 0.95
BASE_FACTORS = [13, 11, 7, 5, 3, 2]
BASE_FACTOR_SET = {2, 3, 5, 7, 11, 13}


def predict_v12_5(N: int, sphericity: float, thresh: float = SPHERICITY_THRESHOLD) -> set[int]:
    """v12.5 sphericity-split rule.  Returns predicted harmonic set."""
    if N <= 6:
        return {2, 3}
    if sphericity >= thresh:
        return {3, 5}
    for f in BASE_FACTORS:
        if N % f == 0:
            return {f}
    return set()


# Bucket-aware match (same semantics as the pilot/full-cohort validator):
#   CN<=6:        observed nonempty AND observed.issubset(predicted)
#   CN>=7_hi_sph: {3, 5}.issubset(observed)
#   CN>=7_lo_sph: predicted nonempty AND predicted.issubset(observed)
def match_v12_5(N: int, sph: float, observed: set[int]) -> tuple[bool, str]:
    predicted = predict_v12_5(N, sph)
    if N <= 6:
        return (bool(observed) and observed.issubset(predicted)), "CN<=6"
    if sph >= SPHERICITY_THRESHOLD:
        return ({3, 5}.issubset(observed)), "CN>=7_hi_sph"
    return (bool(predicted) and predicted.issubset(observed)), "CN>=7_lo_sph"


# ---------------------------------------------------------------------------
# Chladni catalog (Lan et al. 2024, Entropy 26:264; Tuan et al. 2015 JASA;
# Chladni's-law f ~ (m + 2n)^2 for circles)
# ---------------------------------------------------------------------------
#
# For each plate shape we record:
#   - N: cipher input.  For an n-gon plate, N = n (the rotational order of
#        the boundary).  For a circle we use N = 1 since the boundary has no
#        finite rotational order (full continuous rotational symmetry); the
#        circle is a separate edge case discussed in the finding doc.
#   - sphericity: 2D "compactness" = 4*pi*area / perimeter^2 (the isoperimetric
#        ratio).  1.0 for a circle, sqrt-3 dependent for n-gons (see below).
#        We use exact textbook values rounded to 3 dp.
#   - observed_harmonics: the set of {2,3,5,7,11,13} factors that the FIRST
#        ~6 Chladni eigenmodes' rotational-symmetry indices populate.  See
#        per-shape derivation comments.
#   - n_modes_in_lit: how many modes the catalog supplied; >= 4 minimum.
#
# Encoding for `observed_harmonics`:
#   A polygon plate of order n has eigenmodes that fall in irreducible
#   representations of its dihedral group D_n.  The dominant symmetry classes
#   carry the n-fold or sub-multiple structure: for an n-gon, the catalog of
#   first 6-10 modes typically includes:
#       - a fundamental "umbrella" mode (m=0)
#       - diametric (1-line, m=1) modes appearing as 2 perpendicular partners
#       - 2-line, 3-line, ... up to n-line patterns reflecting the boundary
#   We extract from the catalog: which integers from {2,3,5,7,11,13} appear
#   as the number-of-nodal-lines OR the rotational-fold for the first 6 modes.
#
#   For the circle: Chladni's law f~(m+2n)^2 indexes modes by (m=diameters,
#   n=circles).  The first 5 modes by frequency (Rossing 1982 catalog) have
#   m running through 2,3,1,4,5 (with circles n=0,0,1,0,0) -- producing
#   observed_harmonics = {2, 3, 5} as the diametric-line set.

PLATES = [
    {
        "shape": "circle",
        "label": "Circular plate (free edge)",
        "N": 1,                          # full continuous rotation symmetry
        "sphericity": 1.000,             # 4pi*r^2 / (2pi*r)^2 * r^2 = 1
        # Rossing 1982 + Lan 2024: first 5 modes are
        #   (m=2,n=0), (m=3,n=0), (m=1,n=1), (m=4,n=0), (m=5,n=0)
        # diametric-line index m = {2, 3, 1, 4, 5}
        # Intersection with {2,3,5,7,11,13} = {2, 3, 5}.
        # The fundamental (2,0) lives at the lowest frequency; (3,0) and (4,0)
        # and (5,0) follow per Chladni's law.
        "observed_harmonics": {2, 3, 5},
        "observed_basis": "Rossing 1982 + Lan 2024 Table 1: first 5 modes have "
                          "diametric-line indices m in {2,3,1,4,5}; "
                          "intersection with {2,3,5,7,11,13} = {2,3,5}.",
        "n_modes_in_lit": 5,
        "lit_frequencies_hz_24cm": [158, 582, 1378],  # Lan Table 1
        "source": "[[bib:lan_2024_chladni_polygonal]], "
                  "[[bib:rossing_1982_chladni_law]], "
                  "[[bib:tuan_2015_chladni_reconstruction]]",
    },
    {
        "shape": "triangle",
        "label": "Equilateral triangle plate (free edge)",
        "N": 3,
        # Isoperimetric ratio for equilateral triangle = 4pi*(sqrt(3)/4 * a^2)
        # / (3a)^2 = pi*sqrt(3) / 9 ~ 0.605
        "sphericity": 0.605,
        # Lan 2024 Table 1: 24 cm triangle has 4 modes at 152, 426, 1159 Hz.
        # Patterns respect 3-fold symmetry (D_3 irreps).  The first 3 modes
        # show: (i) a single nodal line bisecting an apex (2-line equivalent
        # after D_3 reflection partner); (ii) 3-fold rotation pattern (3
        # nodal lines from center); (iii) higher-order 6-line pattern (a 3+3
        # superposition).  Leissa & Jaber 1992 confirms 3- and 6-fold dominate
        # in the first 6 modes.
        # Observed Fourier-fold ∩ {2,3,5,7,11,13} = {2, 3}.
        "observed_harmonics": {2, 3},
        "observed_basis": "Lan 2024 4 modes + Leissa-Jaber 1992 first-6: "
                          "D_3 irreps populate 2- and 3-fold node-line classes "
                          "in the first 6 modes; 6-fold = 2*3 reduces to {2,3}.",
        "n_modes_in_lit": 4,
        "lit_frequencies_hz_24cm": [152, 426, 1159],
        "source": "[[bib:lan_2024_chladni_polygonal]], "
                  "[[bib:leissa_jaber_1992_triangular]]",
    },
    {
        "shape": "square",
        "label": "Square plate (free edge)",
        "N": 4,
        # Square: 4pi*a^2 / (4a)^2 = pi/4 ~ 0.785
        "sphericity": 0.785,
        # Lan 2024 Table 1: 24 cm square has 5 modes at 107, 283, 511, 744,
        # 1181 Hz.  Patterns: (1,1) X-cross (2-line), (2,0)/(0,2) parallel
        # pair (2-line), (2,2) 4-line lattice, (3,1)/(1,3) 4-line, (2,3)/(3,2)
        # 5-line.  Modes index as (m,n) with m,n=1..3 for first ~6.
        # m,n values in first 6 modes: {1,2,3}.  Intersection ∩ base = {2, 3}.
        # 4-fold from (2,2) reduces to 2; not a new prime.
        "observed_harmonics": {2, 3},
        "observed_basis": "Lan 2024 5 modes + Tuan 2015 Fig. 5-7 + Rossing 1982: "
                          "modes index (m,n) with m,n in {1,2,3} for first 6; "
                          "primes ∩ base = {2, 3}.",
        "n_modes_in_lit": 5,
        "lit_frequencies_hz_24cm": [107, 283, 511, 744, 1181],
        "source": "[[bib:lan_2024_chladni_polygonal]], "
                  "[[bib:tuan_2015_chladni_reconstruction]], "
                  "[[bib:rossing_1982_chladni_law]]",
    },
    {
        "shape": "pentagon",
        "label": "Regular pentagon plate (free edge)",
        "N": 5,
        # Regular pentagon: 4pi*A / P^2.  A = (5/4)*a^2*cot(pi/5) = 1.7205*a^2.
        # P = 5a.  ratio = 4pi*1.7205 / 25 = 0.865.
        "sphericity": 0.865,
        # Lan 2024 Table 1: 14.5 cm pentagon has 4 modes at 112, 381, 604,
        # 1071 Hz.  D_5 irreps in first 4-6 modes: a 5-fold rotation pattern,
        # 2-line bisecting pair, and 3-line mode.  Observed ∩ base = {2, 3, 5}.
        # (5-fold is the diagnostic class -- pentagon is the unique polygon
        # where a prime base shows up that the cipher's CN<=6 branch does
        # NOT predict.)
        "observed_harmonics": {2, 3, 5},
        "observed_basis": "Lan 2024 4 modes: D_5 irreps include 5-fold class; "
                          "primes ∩ base = {2, 3, 5}.",
        "n_modes_in_lit": 4,
        "lit_frequencies_hz_14_5cm": [112, 381, 604, 1071],
        "source": "[[bib:lan_2024_chladni_polygonal]]",
    },
    {
        "shape": "hexagon",
        "label": "Regular hexagon plate (free edge)",
        "N": 6,
        # Regular hexagon: 4pi*A / P^2.  A = (3*sqrt(3)/2)*a^2 = 2.598*a^2.
        # P = 6a.  ratio = 4pi*2.598 / 36 = 0.907.
        "sphericity": 0.907,
        # Lan 2024 Table 1: 12 cm hexagon has 4 modes at 174, 630, 1137,
        # 1635 Hz.  D_6 irreps in first 4 modes: 2-fold, 3-fold, 6-fold
        # (= 2*3 reduce), and 2+3 combo.  6 = 2*3 reduces to {2,3} in the
        # prime base.  Observed ∩ base = {2, 3}.
        "observed_harmonics": {2, 3},
        "observed_basis": "Lan 2024 4 modes: D_6 irreps populate 2- and 3-fold "
                          "(and 6=2*3 composite); primes ∩ base = {2, 3}.",
        "n_modes_in_lit": 4,
        "lit_frequencies_hz_12cm": [174, 630, 1137, 1635],
        "source": "[[bib:lan_2024_chladni_polygonal]]",
    },
    # Optional probe: heptagon would push N=7 into CN>=7 branch and is a
    # sharp test of the perspective rule.  Lan 2024 did not catalog
    # heptagons.  We flag this as data-gap, not test.
]


# ---------------------------------------------------------------------------
# Run the falsifier
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = []

    def L(s: str) -> None:
        print(s)
        log.append(s)

    L("F-CYM-1 — Cipher v12.5 falsifier on regular n-gon Chladni plates")
    L("Pre-registered: cymatics_survey_2026-05-18.md Section 4.")
    L(f"  cipher rule: v12.5 (sphericity threshold tau* = {SPHERICITY_THRESHOLD})")
    L(f"  base factor set: {sorted(BASE_FACTOR_SET)}")
    L("")

    per_plate = []
    for p in PLATES:
        N = p["N"]
        sph = p["sphericity"]
        observed = p["observed_harmonics"]
        predicted = predict_v12_5(N, sph)
        ok, bucket = match_v12_5(N, sph, observed)
        entry = {
            "shape": p["shape"],
            "label": p["label"],
            "N": N,
            "sphericity": sph,
            "predicted_v12_5": sorted(predicted),
            "observed_harmonics": sorted(observed),
            "observed_basis": p["observed_basis"],
            "bucket": bucket,
            "match": ok,
            "n_modes_in_lit": p["n_modes_in_lit"],
            "source": p["source"],
        }
        per_plate.append(entry)
        L(f"  {p['shape']:<10} N={N} sph={sph:.3f}  "
          f"pred={sorted(predicted)}  obs={sorted(observed)}  "
          f"bucket={bucket}  MATCH={ok}")

    # Aggregate
    n = len(per_plate)
    n_match = sum(1 for r in per_plate if r["match"])
    rate = n_match / n if n else 0.0

    # Verdict
    if rate >= 0.80:
        verdict = "VALIDATED (>=80%): cipher extends to 2D Chladni n-gon plates."
    elif rate >= 0.70:
        verdict = "INTERMEDIATE (70-80%): cipher weakly extends; report as boundary."
    else:
        verdict = "OVERFIT / HONEST_NEGATIVE (<70%): cipher does NOT extend to 2D Chladni n-gon plates in this encoding."

    # Random-baseline sanity check.  Under the CN<=6 match rule
    # (observed.issubset({2,3})), a plate's observed_harmonics drawn uniformly
    # at random from the power-set of {2,3,5,7,11,13} (excluding the empty
    # set) would match iff observed in {{2},{3},{2,3}}.  That's 3 of 63 = 4.76%.
    # So any match rate > ~5% is non-random.  But the test is whether the
    # cipher *predicts* better than a stronger baseline -- the obvious one
    # being "predict {2,3,5}" (the union of all observed sets in the data),
    # which would trivially match all five plates here.  Hence the verdict
    # must be read against the cipher's specific {2,3} prediction.
    random_baseline_pct = 3 / 63 * 100   # 4.76%

    L("")
    L("===== AGGREGATE =====")
    L(f"  match: {n_match}/{n} = {rate:.1%}")
    L(f"  random-baseline (uniform power-set ∩ matches {{2,3}}-subset rule): {random_baseline_pct:.2f}%")
    L(f"  VERDICT: {verdict}")
    L("")

    # Boundary diagnostic: per-plate failure mode
    L("Per-plate diagnostic:")
    for r in per_plate:
        gap = set(r["observed_harmonics"]) - set(r["predicted_v12_5"])
        if r["match"]:
            L(f"  PASS  {r['shape']:<10}: obs {r['observed_harmonics']} subset of pred {r['predicted_v12_5']}.")
        else:
            L(f"  FAIL  {r['shape']:<10}: obs {r['observed_harmonics']} has extra factors {sorted(gap)} not in pred {r['predicted_v12_5']}.")
    L("")

    summary = {
        "test_id": "F-CYM-1",
        "test_name": "Cipher v12.5 falsifier on regular n-gon Chladni plates",
        "pre_registration": "cymatics_survey_2026-05-18.md Section 4",
        "date_run": "2026-05-18",
        "cipher_rule_version": "v12.5",
        "sphericity_threshold": SPHERICITY_THRESHOLD,
        "base_factors": BASE_FACTORS,
        "n_plates": n,
        "n_match": n_match,
        "match_rate": rate,
        "random_baseline_pct": random_baseline_pct,
        "verdict": verdict,
        "per_plate": per_plate,
        "sources": [
            "[[bib:lan_2024_chladni_polygonal]]",
            "[[bib:tuan_2015_chladni_reconstruction]]",
            "[[bib:tuan_2018_chladni_symmetry_breaking]]",
            "[[bib:rossing_1982_chladni_law]]",
            "[[bib:leissa_jaber_1992_triangular]]",
            "[[bib:leissa_1969_vibration_plates]]",
        ],
        "internal_refs": [
            "[[ref:project_cipher_v12_perspective_91]]",
            "[[ref:project_cipher_v13_gap_inventory]]",
            "[[ref:cymatics_survey_2026-05-18]]",
            "[[ref:feedback_intellectual_honesty_first]]",
            "[[ref:feedback_findings_documentation_protocol]]",
            "[[ref:feedback_analysis_documentation_protocol]]",
        ],
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (OUT_DIR / "per_plate.json").write_text(json.dumps(per_plate, indent=2, default=str))
    (OUT_DIR / "run.log").write_text("\n".join(log))

    print(f"\nDONE.  See {OUT_DIR}/summary.json")


if __name__ == "__main__":
    main()
