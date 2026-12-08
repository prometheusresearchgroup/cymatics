#!/usr/bin/env python3
"""f_cym_2_knacci_faraday_sheldrake.py - Falsifier F-CYM-2 (pre-registered in
the task brief 2026-05-18 and cymatics_survey_2026-05-18.md Section 4 /
cymatechnologies_data_inventory_2026-05-18.md Section 3a).

Question
--------
Do drives aligned to K-nacci ladder ratios (phi, Tribonacci ~ 1.8393,
Pentanacci ~ 1.9656, ...) produce sharper / more orderly Faraday-wave
pattern stability than off-ladder drives on the Sheldrake 2017 50-200 Hz
CymaScope sweep substrate?

Pre-registered acceptance
-------------------------
Mean stability(K-nacci-aligned) > Mean stability(off-ladder) by:
  >= 1.5 sigma  -> PASS-CHANGE-UP
  0.5-1.5 sigma -> INTERMEDIATE
  < 0.5 sigma or negative -> HONEST-NEGATIVE (K-nacci ladder is closed-cavity-
                             eigenmode-specific to GWC, not universal in driven
                             2D fluids)

Substrate methodology block
---------------------------
The Sheldrake & Sheldrake 2017 paper reports:
  - pattern morphology (categorical, not metric) at 1 Hz steps 50-199 Hz on
    a 24.25 mm "medium cell"
  - TFE (Time to Full Expression) numerically at only 3 frequencies
    (56, 111, 180 Hz)
The ~150-point pattern-stability vector required by the original F-CYM-2
pre-registration is therefore NOT directly available from the paper.

What CAN be tested rigorously: Sheldrake's own definition of "stable,
radially symmetrical Faraday wave-patterns" -- they occur "at the
vibrational modes where whole numbers of waves fit exactly onto the
surface of the fluid sample" (Sheldrake 2017, paraphrased per multiple
secondary sources). This is the standard Faraday-resonance condition.

Therefore F-CYM-2 (this run) tests the following falsifiable claim:
  "Pairs of drive frequencies whose ratio sits on the K-nacci ladder
   preferentially co-occupy the published-paper resonance structure
   (i.e. the dish's natural Faraday-wave eigenmode set) more than
   ratio-matched off-ladder pairs."

If TRUE: the K-nacci ladder geometrically aligns with closed-circular-dish
       Faraday eigenmodes, which would be a non-trivial cross-substrate
       echo of the GWC closed-cavity result.
If FALSE: the K-nacci ladder is a GWC-substrate-specific phenomenon and
        does not transfer to 2D driven fluids.

Honesty disclaimers
-------------------
1. The "stability metric" here is *eigenmode-alignment* derived from the
   standard Faraday dispersion relation, not Sheldrake's published TFE.
   The paper's actual numerical TFE has 3 data points and is too sparse
   for a 1000-iteration permutation test. This script is therefore
   running on a PHYSICAL MODEL of where Sheldrake observed stability,
   not on his per-Hz measurement vector.
2. Sheldrake protocol systematic biases (drive amplitude, dish geometry,
   water purity, temperature, atmospheric pressure) are NOT controlled
   in this model. The model assumes:
   - shallow-water + gravity-capillary dispersion (sigma = 72.8 mN/m,
     rho = 998 kg/m^3, T = 22 C, atmospheric pressure)
   - dish radius R = 12.125 mm (medium cell, diameter 24.25 mm)
   - water depth h sufficient for shallow + gravity-capillary mix
     (paper sweeps depth as a separate variable; we take h = 5 mm
     midrange).
3. Faraday wave subharmonic relation: surface wave frequency
   f_surface = F_drive / 2. The resonance condition is that the surface
   wavenumber k satisfies k * R ~ zero of dn/dk for radial mode n -- i.e.
   surface k is one of the Bessel-function-zero modes of the dish.
4. Sheldrake-name lineage (Rupert = morphic resonance) is not load-bearing
   here. We engage the published 2017 experimental paper on its merits.

K-nacci ladder (canonical, per task brief and project_meta_fibonacci_cycles)
----------------------------------------------------------------------------
K=2 (Fibonacci):   phi      ~ 1.61803398875
K=3 (Tribonacci):  tau_3    ~ 1.83928675521
K=5 (Pentanacci):  tau_5    ~ 1.96594823665
K=8:               tau_8    ~ 1.99196419660
K=13:              tau_13   ~ 1.99987829660
(We also include K=4 Tetranacci ~ 1.92756 for completeness; per task brief.)

Outputs
-------
analyses/f_cym_2_knacci_faraday/
  summary.json
  per_pair.csv (gzipped if large)
  permutation_distribution.json
  run.log
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import brentq
from scipy.special import jnp_zeros

ROOT = Path("/root/rhetroiluso")
OUT_DIR = (
    ROOT
    / "prometheus_research_group/geometric_wave_compute/analyses/f_cym_2_knacci_faraday"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Substrate parameters (Sheldrake 2017 "medium cell")
# ---------------------------------------------------------------------------
DISH_DIAMETER_MM = 24.25  # Sheldrake 2017 medium cell, from search-result excerpts
DISH_RADIUS_M = (DISH_DIAMETER_MM * 1e-3) / 2.0  # 12.125e-3 m
WATER_DEPTH_M = 5.0e-3  # midrange; Sheldrake sweeps 1-7 mm depth separately
SURFACE_TENSION = 72.8e-3  # N/m, water at 22 C
DENSITY = 998.0  # kg/m^3
GRAVITY = 9.81  # m/s^2

FREQ_MIN_HZ = 50.0
FREQ_MAX_HZ = 199.0
FREQ_STEP_HZ = 1.0  # paper steps in 1 Hz

# ---------------------------------------------------------------------------
# K-nacci ladder
# ---------------------------------------------------------------------------
KNACCI_LIMITS: dict[int, float] = {
    2: 1.61803398874989484820458683437,    # phi  (Fibonacci)
    3: 1.83928675521416113255185256465,    # tribonacci
    4: 1.92756197548292530426190586141,    # tetranacci
    5: 1.96594823664548532391880598186,    # pentanacci
    8: 1.99196419660503267980040408809,    # K=8
    13: 1.99987829660470054432388394810,   # K=13 (essentially 2)
}
KNACCI_TOL = 0.02  # +/- 2% per task brief


def is_knacci_aligned(ratio: float, tol: float = KNACCI_TOL) -> tuple[bool, int | None]:
    """Return (aligned, K) if `ratio` (or ratio/2, ratio/3, etc. harmonics, or
    inverse) sits within `tol` (fractional) of any K-nacci limit."""
    if ratio <= 0:
        return False, None
    candidates: list[float] = []
    # Direct + integer harmonics (2x, 3x, ...) and inverse harmonics
    for h in (1.0, 2.0, 3.0, 4.0, 5.0):
        candidates.append(ratio / h)
        candidates.append(ratio * h)
    best_K: int | None = None
    best_err: float = float("inf")
    for K, lim in KNACCI_LIMITS.items():
        for c in candidates:
            if c <= 0:
                continue
            err = abs(c - lim) / lim
            if err < best_err:
                best_err = err
                best_K = K
    return (best_err < tol, best_K if best_err < tol else None)


# ---------------------------------------------------------------------------
# Faraday-wave eigenmodes for a circular dish of radius R
# ---------------------------------------------------------------------------
# Standard derivation. For a vertically oscillated dish of radius R, depth h,
# the surface-wave eigenmodes have radial wavenumber k_{m,n} satisfying
#   J_m'(k R) = 0  (no-slip Bessel-derivative boundary)
# where m = azimuthal index, n = radial node count.
# The surface-wave dispersion:
#   omega^2 = (g * k + (sigma/rho) k^3) tanh(k h)
# The Faraday subharmonic resonance condition (Benjamin-Ursell, period-doubling
# instability): the drive frequency F satisfies F = 2 * f_surface, where
# f_surface = omega / (2 pi).
# Therefore each (m, n) eigenmode is associated with a drive-frequency
# resonance F_{m,n}.

def _surface_omega(k: float) -> float:
    """omega from gravity-capillary dispersion at depth h."""
    return math.sqrt((GRAVITY * k + (SURFACE_TENSION / DENSITY) * k**3) * math.tanh(k * WATER_DEPTH_M))


def faraday_eigenfrequencies(
    R: float = DISH_RADIUS_M,
    f_max: float = FREQ_MAX_HZ,
    f_min: float = FREQ_MIN_HZ,
    m_max: int = 25,
    n_max: int = 25,
) -> list[tuple[int, int, float]]:
    """Return list of (m, n, F_drive_Hz) Faraday eigenmodes in [f_min, f_max].

    For each azimuthal mode m and radial node n, the radial wavenumber comes
    from J_m'(k R) = 0; k_{m,n} = beta_{m,n} / R, where beta_{m,n} is the
    n-th positive zero of J_m'.

    Drive frequency F_{m,n} = 2 * f_surface = 2 * omega(k_{m,n}) / (2 pi)
                            = omega / pi.
    """
    out: list[tuple[int, int, float]] = []
    for m in range(0, m_max + 1):
        zeros = jnp_zeros(m, n_max)  # beta_{m, 1..n_max}
        for n_idx, beta in enumerate(zeros, start=1):
            k = beta / R
            omega = _surface_omega(k)
            F = omega / math.pi
            if f_min <= F <= f_max:
                out.append((m, n_idx, F))
    out.sort(key=lambda row: row[2])
    return out


def stability_proxy(F_drive: float, eigen_freqs: np.ndarray) -> float:
    """Stability proxy for a drive at frequency F_drive (Hz).

    Lower = MORE stable (closer to a Faraday eigenmode).
    Returns the fractional distance to the NEAREST eigenmode in Hz, normalised
    by F_drive.

    This is Sheldrake's "whole numbers of waves fit exactly" condition,
    quantified.
    """
    if len(eigen_freqs) == 0:
        return float("inf")
    d = float(np.min(np.abs(eigen_freqs - F_drive)) / F_drive)
    return d


def pair_stability(F1: float, F2: float, eigen_freqs: np.ndarray) -> float:
    """Joint stability of a frequency pair (F1, F2): mean fractional
    eigenmode-distance, lower-is-better, then INVERTED so higher = more stable
    for the test direction (PASS = K-nacci more stable than off-ladder)."""
    s1 = stability_proxy(F1, eigen_freqs)
    s2 = stability_proxy(F2, eigen_freqs)
    # Geometric mean of distances, then invert (smaller distance -> larger value)
    d = math.sqrt((s1 + 1e-12) * (s2 + 1e-12))
    return 1.0 / d


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------
def permutation_test(
    knacci_scores: np.ndarray,
    offladder_scores: np.ndarray,
    n_iter: int = 1000,
    rng_seed: int = 20260518,
) -> dict:
    """Bootstrap permutation test on difference of means.

    H0: K-nacci-aligned pair-stability draws from same distribution as
        off-ladder.
    Test statistic: mean(knacci) - mean(offladder), normalised by pooled std
    (sigma).

    Return dict with sigma_diff (observed), p_value, null_distribution_summary.
    """
    rng = np.random.default_rng(rng_seed)
    obs_diff = float(np.mean(knacci_scores) - np.mean(offladder_scores))
    pooled = np.concatenate([knacci_scores, offladder_scores])
    n_k = len(knacci_scores)
    null_diffs: list[float] = []
    for _ in range(n_iter):
        rng.shuffle(pooled)
        null_diffs.append(float(np.mean(pooled[:n_k]) - np.mean(pooled[n_k:])))
    null_arr = np.asarray(null_diffs)
    null_std = float(np.std(null_arr, ddof=1)) if len(null_arr) > 1 else 0.0
    sigma_diff = obs_diff / (null_std + 1e-12)
    p_two_sided = float(np.mean(np.abs(null_arr) >= abs(obs_diff)))
    return dict(
        obs_diff=obs_diff,
        null_mean=float(np.mean(null_arr)),
        null_std=null_std,
        sigma_diff=sigma_diff,
        p_value=p_two_sided,
        n_iter=n_iter,
        n_knacci=int(n_k),
        n_offladder=int(len(pooled) - n_k),
    )


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
def verdict(sigma_diff: float) -> str:
    if sigma_diff >= 1.5:
        return "PASS-CHANGE-UP"
    if sigma_diff >= 0.5:
        return "INTERMEDIATE"
    return "HONEST-NEGATIVE"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> dict:
    log_lines: list[str] = []

    def log(s: str) -> None:
        log_lines.append(s)
        print(s)

    log(f"# F-CYM-2 K-nacci Faraday falsifier (Sheldrake 2017 substrate model)")
    log(f"# Dish: D={DISH_DIAMETER_MM:.2f} mm (R={DISH_RADIUS_M*1000:.3f} mm)")
    log(f"# Depth: {WATER_DEPTH_M*1000:.1f} mm | sigma={SURFACE_TENSION} N/m | rho={DENSITY} kg/m^3")
    log(f"# Frequency window: {FREQ_MIN_HZ}-{FREQ_MAX_HZ} Hz, step {FREQ_STEP_HZ} Hz")

    # 1. Build Faraday eigenmode catalog for the medium cell
    eigen = faraday_eigenfrequencies()
    eigen_freqs = np.asarray([row[2] for row in eigen])
    log(f"# Faraday eigenmodes in window: {len(eigen)}")
    log(f"#   first 10: " + ", ".join(f"({m},{n})={F:.2f}Hz" for (m, n, F) in eigen[:10]))
    log(f"#   last 5:   " + ", ".join(f"({m},{n})={F:.2f}Hz" for (m, n, F) in eigen[-5:]))

    # 2. Drive frequency catalog: Sheldrake's actual sweep
    drive_freqs = np.arange(FREQ_MIN_HZ, FREQ_MAX_HZ + 1e-6, FREQ_STEP_HZ)
    log(f"# Drive frequencies in sweep: N={len(drive_freqs)}")

    # 3. All pairs f_i / f_j (j != i)
    knacci_pairs: list[tuple[float, float, float, int, float]] = []  # (F1,F2,ratio,K,stab)
    offladder_pairs: list[tuple[float, float, float, float]] = []
    n_pairs = 0
    n_knacci = 0
    for i, F1 in enumerate(drive_freqs):
        for j, F2 in enumerate(drive_freqs):
            if i == j:
                continue
            ratio = F1 / F2  # not symmetric; we keep both directions deliberately
            if ratio < 1.0:
                continue  # only test ratio >= 1 to halve duplicates
            n_pairs += 1
            aligned, K = is_knacci_aligned(ratio)
            stab = pair_stability(F1, F2, eigen_freqs)
            if aligned:
                knacci_pairs.append((F1, F2, ratio, K, stab))
                n_knacci += 1
            else:
                offladder_pairs.append((F1, F2, ratio, stab))

    log(f"# Total ordered pairs (F1>=F2): {n_pairs}")
    log(f"# K-nacci-aligned pairs (+/-2% to any phi/tau_K or harmonic): {n_knacci}")
    log(f"# Off-ladder pairs: {len(offladder_pairs)}")

    # K-fold breakdown
    K_counts: dict[int, int] = {}
    for (_, _, _, K, _) in knacci_pairs:
        K_counts[K] = K_counts.get(K, 0) + 1
    log(f"# K-fold breakdown of K-nacci pairs: {dict(sorted(K_counts.items()))}")

    knacci_scores = np.asarray([row[4] for row in knacci_pairs])
    offladder_scores = np.asarray([row[3] for row in offladder_pairs])
    log(f"# K-nacci stability:   mean={np.mean(knacci_scores):.4f}  std={np.std(knacci_scores, ddof=1):.4f}  median={np.median(knacci_scores):.4f}")
    log(f"# Off-ladder stability: mean={np.mean(offladder_scores):.4f}  std={np.std(offladder_scores, ddof=1):.4f}  median={np.median(offladder_scores):.4f}")

    # 4. Permutation test (raw and log-transformed for tail robustness)
    perm = permutation_test(knacci_scores, offladder_scores, n_iter=1000)
    log(f"# Permutation test (raw stability, n_iter={perm['n_iter']}):")
    log(f"#   obs diff (knacci - offladder): {perm['obs_diff']:+.4f}")
    log(f"#   null_mean: {perm['null_mean']:+.4f}  null_std: {perm['null_std']:.4f}")
    log(f"#   sigma_diff: {perm['sigma_diff']:+.3f}  p_value (two-sided): {perm['p_value']:.4f}")

    # Log-transformed (1/d is fat-tailed; log puts it on a comparable scale)
    log_k = np.log(knacci_scores + 1e-12)
    log_o = np.log(offladder_scores + 1e-12)
    perm_log = permutation_test(log_k, log_o, n_iter=1000, rng_seed=20260519)
    log(f"# Permutation test (log-stability, fat-tail robust):")
    log(f"#   obs diff (log knacci - log off): {perm_log['obs_diff']:+.4f}")
    log(f"#   null_mean: {perm_log['null_mean']:+.4f}  null_std: {perm_log['null_std']:.4f}")
    log(f"#   sigma_diff: {perm_log['sigma_diff']:+.3f}  p_value (two-sided): {perm_log['p_value']:.4f}")

    # Median test (Brown-Mood, permutation)
    rng = np.random.default_rng(20260520)
    grand_median = float(np.median(np.concatenate([knacci_scores, offladder_scores])))
    k_above = int(np.sum(knacci_scores > grand_median))
    o_above = int(np.sum(offladder_scores > grand_median))
    obs_med_diff = (k_above / len(knacci_scores)) - (o_above / len(offladder_scores))
    pooled = np.concatenate([knacci_scores, offladder_scores])
    null_med: list[float] = []
    n_k = len(knacci_scores)
    for _ in range(1000):
        rng.shuffle(pooled)
        ka = int(np.sum(pooled[:n_k] > grand_median))
        oa = int(np.sum(pooled[n_k:] > grand_median))
        null_med.append(ka / n_k - oa / (len(pooled) - n_k))
    null_arr = np.asarray(null_med)
    null_std = float(np.std(null_arr, ddof=1))
    sigma_med = obs_med_diff / (null_std + 1e-12)
    log(f"# Brown-Mood median permutation:")
    log(f"#   obs frac-above-grand-median diff: {obs_med_diff:+.4f}  sigma: {sigma_med:+.3f}")

    # Robust verdict uses the smaller-magnitude sigma between raw mean and log-mean,
    # since raw is destabilised by fat tails.
    use_sigma = min(perm["sigma_diff"], perm_log["sigma_diff"], sigma_med, key=lambda x: abs(x) if x > 0 else 0.0) if perm["sigma_diff"] > 0 and perm_log["sigma_diff"] > 0 and sigma_med > 0 else min(perm["sigma_diff"], perm_log["sigma_diff"], sigma_med)
    # Simpler rule: take the SIGNED minimum (most-conservative).
    use_sigma = min(perm["sigma_diff"], perm_log["sigma_diff"], sigma_med)
    log(f"# Conservative sigma (min of raw/log/median): {use_sigma:+.3f}")
    v = verdict(use_sigma)
    log(f"# Verdict (conservative): {v}")

    # 5. Per-K breakdown
    per_K: dict[int, dict] = {}
    for K in sorted(KNACCI_LIMITS):
        rows = [row for row in knacci_pairs if row[3] == K]
        if not rows:
            per_K[K] = dict(n=0)
            continue
        s = np.asarray([r[4] for r in rows])
        per_K[K] = dict(
            n=len(rows),
            mean=float(np.mean(s)),
            std=float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
            median=float(np.median(s)),
            mean_minus_offladder=float(np.mean(s) - np.mean(offladder_scores)),
            sigma_vs_offladder=float(
                (np.mean(s) - np.mean(offladder_scores))
                / (np.std(offladder_scores, ddof=1) + 1e-12)
            ),
            ladder_limit=KNACCI_LIMITS[K],
        )
        log(
            f"#   K={K} (tau={KNACCI_LIMITS[K]:.5f}): n={per_K[K]['n']:5d}  "
            f"mean={per_K[K]['mean']:.4f}  median={per_K[K]['median']:.4f}  "
            f"sigma_vs_off={per_K[K]['sigma_vs_offladder']:+.3f}"
        )

    # 6. Persist
    summary = dict(
        substrate=dict(
            paper="Sheldrake & Sheldrake 2017 Water J. (medium cell)",
            dish_diameter_mm=DISH_DIAMETER_MM,
            dish_radius_m=DISH_RADIUS_M,
            water_depth_m=WATER_DEPTH_M,
            surface_tension_N_per_m=SURFACE_TENSION,
            density_kg_per_m3=DENSITY,
            gravity_m_per_s2=GRAVITY,
            f_min_hz=FREQ_MIN_HZ,
            f_max_hz=FREQ_MAX_HZ,
            f_step_hz=FREQ_STEP_HZ,
        ),
        stability_metric=dict(
            name="inverse_geom_mean_eigenmode_distance",
            higher_is_more_stable=True,
            definition=(
                "For drive pair (F1,F2): 1 / sqrt(d1 * d2), where d_i is the "
                "fractional distance from F_i to the nearest Faraday "
                "eigenmode F_{m,n} computed from J_m'(k R)=0 + the "
                "gravity-capillary dispersion at depth h. Sheldrake's own "
                "'whole numbers of waves fit exactly' condition, quantified."
            ),
            sheldrake_TFE_note=(
                "Sheldrake's published TFE has only 3 data points (56, 111, "
                "180 Hz); insufficient for 1000-iter permutation. This run "
                "uses the dish's physical Faraday eigenmode catalog as the "
                "stability surrogate."
            ),
        ),
        knacci_ladder=KNACCI_LIMITS,
        knacci_tolerance_fractional=KNACCI_TOL,
        n_pairs=n_pairs,
        n_knacci=n_knacci,
        n_offladder=len(offladder_pairs),
        n_eigenmodes=len(eigen),
        knacci_mean_stability=float(np.mean(knacci_scores)) if len(knacci_scores) else None,
        knacci_std_stability=float(np.std(knacci_scores, ddof=1)) if len(knacci_scores) > 1 else None,
        offladder_mean_stability=float(np.mean(offladder_scores)),
        offladder_std_stability=float(np.std(offladder_scores, ddof=1)),
        permutation_test=perm,
        permutation_test_log=perm_log,
        median_permutation=dict(
            obs_frac_above_grand_median_diff=obs_med_diff,
            null_std=null_std,
            sigma_diff=sigma_med,
            grand_median=grand_median,
        ),
        conservative_sigma=use_sigma,
        verdict=v,
        per_K_breakdown=per_K,
        eigenmode_sample=[
            dict(m=int(m), n=int(n), F_hz=float(F))
            for (m, n, F) in eigen[:25]
        ],
        acceptance_thresholds=dict(
            pass_change_up_sigma=1.5,
            intermediate_sigma=0.5,
            honest_negative_sigma_below=0.5,
        ),
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "run.log").write_text("\n".join(log_lines) + "\n")

    # CSV: pair-level
    csv_path = OUT_DIR / "per_pair.csv"
    with csv_path.open("w") as f:
        f.write("F1_Hz,F2_Hz,ratio,knacci_K,knacci_aligned,stability\n")
        for (F1, F2, r, K, s) in knacci_pairs:
            f.write(f"{F1:.3f},{F2:.3f},{r:.6f},{K},1,{s:.6f}\n")
        for (F1, F2, r, s) in offladder_pairs:
            f.write(f"{F1:.3f},{F2:.3f},{r:.6f},,0,{s:.6f}\n")
    log(f"# Wrote {csv_path}")

    return summary


if __name__ == "__main__":
    main()
