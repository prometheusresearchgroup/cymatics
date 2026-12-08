"""Construction-equality null checks for the cymatic discovery simulator.

Per `project_cipher_multi_layer_framework.md` (mandatory check):

    For every test, before promoting a verdict, run the null check:
    - Would the SAME prediction work under a DIFFERENT cipher layer choice?
    - Would a NON-CIPHER prediction at the same layer score similarly?
    - Would the prediction pass under a RANDOM choice of cipher vocabulary
      integers?
    - Are we choosing the layer POST-HOC after seeing the data?

For Phase 1 we implement scoring nulls for each observable. Each null returns
a (label, score) pair; the simulator's analysis layer compares the cipher
prediction's score to the null's score.

The PURPOSE of these nulls is to detect construction-equality:
    - If the random-n-gon null scores the same as canonical_pts on peak_positions,
      then peak_positions doesn't have independent content.
    - If the m ∈ {4, 8, 10} non-cipher null scores the same as the cipher
      m ∈ {3, 5, 7} on symmetry_order, then symmetry_order's cipher prediction
      isn't constraining.
    - If a random uniform OAM distribution scores the same as OAM ℓ = surface m,
      then the radiation-pattern prediction is empty.

Phase 1 implements scalar score functions per null. Phase 2 should add a
permutation distribution and the H0 vs H1 likelihood ratio per observable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Null result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NullCheckResult:
    """Result of one null check.

    Attributes
    ----------
    label : str
        Human-readable label (e.g. 'random_uniform_peaks', 'noncipher_m').
    cipher_score : float
        Score the actual cipher prediction earned.
    null_score : float
        Score the null prediction earned on the same data.
    cipher_beats_null : bool
        cipher_score > null_score (higher = better fit).
    margin : float
        cipher_score - null_score.
    notes : str
    """
    label: str
    cipher_score: float
    null_score: float
    cipher_beats_null: bool
    margin: float
    notes: str = ""


# ---------------------------------------------------------------------------
# Observable 1 — peak positions
# ---------------------------------------------------------------------------

def null_peak_positions_random_ngon(peaks_u: Tuple[float, ...],
                                       cipher_residual: float,
                                       n_random: int = 2000,
                                       seed: int = 0
                                       ) -> NullCheckResult:
    """Null: peaks at uniformly random u angles vs cipher's regular-n-gon.

    Score = mean residual from the nearest regular-n-gon u (lower = better).
    Cipher score is the residual computed in observables.compute_peak_positions.
    Null draws N_random random uniform peak sets of the same n and computes the
    expected residual.
    """
    n = len(peaks_u)
    if n < 2:
        return NullCheckResult(
            label="random_uniform_peaks",
            cipher_score=float("nan"),
            null_score=float("nan"),
            cipher_beats_null=False,
            margin=float("nan"),
            notes="too few peaks to score",
        )

    rng = np.random.default_rng(seed)
    expected_ngon = 2.0 * math.pi / n
    residuals = []
    for _ in range(n_random):
        u_rand = sorted(rng.uniform(0.0, 2.0 * math.pi, size=n))
        spacings = []
        for i in range(n):
            next_u = u_rand[(i + 1) % n]
            if i == n - 1:
                d = (next_u + 2.0 * math.pi) - u_rand[i]
            else:
                d = next_u - u_rand[i]
            spacings.append(d)
        residual = sum(abs(s - expected_ngon) for s in spacings) / n
        residuals.append(residual)
    null_score_mean = float(np.mean(residuals))

    # Lower residual = better fit; cipher beats null if its score is LESS.
    cipher_beats = cipher_residual < null_score_mean
    margin = null_score_mean - cipher_residual  # positive if cipher better
    return NullCheckResult(
        label="random_uniform_peaks",
        cipher_score=cipher_residual,
        null_score=null_score_mean,
        cipher_beats_null=bool(cipher_beats),
        margin=margin,
        notes=(
            f"N_random={n_random} uniformly random u-arrangements of "
            f"n={n} peaks. Lower residual = better; cipher is {'better' if cipher_beats else 'NOT better'}."
        ),
    )


# ---------------------------------------------------------------------------
# Observable 2 — symmetry order
# ---------------------------------------------------------------------------

CIPHER_PRIMES_3D = (3, 5, 7)
CIPHER_COMPOSITES_4D = (6, 12, 24)
NONCIPHER_M = (4, 8, 9, 10)


def null_symmetry_order_noncipher(spectrum_m: Tuple[float, ...],
                                     regime: str
                                     ) -> NullCheckResult:
    """Null: non-cipher m's vs the cipher prediction's m's.

    Score = fractional power in the prediction's m-set.
    """
    total = float(sum(spectrum_m[1:]))  # exclude m=0
    if total <= 0.0:
        return NullCheckResult(
            label="noncipher_m",
            cipher_score=0.0,
            null_score=0.0,
            cipher_beats_null=False,
            margin=0.0,
            notes="zero total power",
        )

    if regime == "3D_regime":
        cipher_set = CIPHER_PRIMES_3D
    elif regime == "4D_regime":
        cipher_set = CIPHER_COMPOSITES_4D
    else:
        cipher_set = ()

    cipher_power = sum(float(spectrum_m[m]) for m in cipher_set if m < len(spectrum_m))
    null_power = sum(float(spectrum_m[m]) for m in NONCIPHER_M if m < len(spectrum_m))
    cipher_frac = cipher_power / total
    null_frac = null_power / total

    return NullCheckResult(
        label="noncipher_m",
        cipher_score=cipher_frac,
        null_score=null_frac,
        cipher_beats_null=bool(cipher_frac > null_frac),
        margin=cipher_frac - null_frac,
        notes=(
            f"Cipher m's for {regime}={cipher_set} vs non-cipher m's={NONCIPHER_M}. "
            f"Higher fractional power = better."
        ),
    )


def null_symmetry_order_random_vocab(spectrum_m: Tuple[float, ...],
                                        regime: str,
                                        n_random: int = 2000,
                                        seed: int = 0
                                        ) -> NullCheckResult:
    """Null: random integers as the 'vocabulary' vs cipher's vocabulary.

    Each random draw picks |cipher_set| integers in [2, len(spectrum_m)-1]
    and sums the fractional power; we compare to cipher's vocabulary.
    """
    total = float(sum(spectrum_m[1:]))
    if total <= 0.0:
        return NullCheckResult(
            label="random_vocab",
            cipher_score=0.0,
            null_score=0.0,
            cipher_beats_null=False,
            margin=0.0,
            notes="zero total power",
        )

    if regime == "3D_regime":
        cipher_set = CIPHER_PRIMES_3D
    elif regime == "4D_regime":
        cipher_set = CIPHER_COMPOSITES_4D
    else:
        return NullCheckResult(
            label="random_vocab",
            cipher_score=0.0,
            null_score=0.0,
            cipher_beats_null=False,
            margin=0.0,
            notes=f"no cipher set defined for regime {regime}",
        )

    cipher_power = sum(float(spectrum_m[m]) for m in cipher_set if m < len(spectrum_m))
    cipher_frac = cipher_power / total

    rng = np.random.default_rng(seed)
    m_max = len(spectrum_m) - 1
    fracs = []
    for _ in range(n_random):
        choice = rng.choice(range(2, m_max + 1), size=len(cipher_set), replace=False)
        random_power = sum(float(spectrum_m[m]) for m in choice)
        fracs.append(random_power / total)
    null_frac = float(np.mean(fracs))

    return NullCheckResult(
        label="random_vocab",
        cipher_score=cipher_frac,
        null_score=null_frac,
        cipher_beats_null=bool(cipher_frac > null_frac),
        margin=cipher_frac - null_frac,
        notes=(
            f"Cipher vocab={cipher_set} fractional power vs random-integer "
            f"vocab of same size (N_random={n_random})."
        ),
    )


# ---------------------------------------------------------------------------
# Observable 3 — radiation pattern (OAM)
# ---------------------------------------------------------------------------

def null_radiation_pattern_uniform_oam(oam_powers: Tuple[float, ...],
                                          predicted_l: int
                                          ) -> NullCheckResult:
    """Null: uniform OAM distribution vs cipher's predicted ℓ.

    Score = fractional power concentrated at the predicted ℓ.
    A uniform distribution puts 1 / (n_modes - 1) at each ℓ ≠ 0.
    """
    total = float(sum(oam_powers[1:]))  # exclude ℓ=0
    if total <= 0.0:
        return NullCheckResult(
            label="uniform_oam",
            cipher_score=0.0,
            null_score=0.0,
            cipher_beats_null=False,
            margin=0.0,
            notes="zero total OAM power",
        )

    if predicted_l < 1 or predicted_l >= len(oam_powers):
        return NullCheckResult(
            label="uniform_oam",
            cipher_score=0.0,
            null_score=0.0,
            cipher_beats_null=False,
            margin=0.0,
            notes=f"predicted_l={predicted_l} out of range",
        )

    cipher_frac = float(oam_powers[predicted_l]) / total
    n_modes_nonzero = len(oam_powers) - 1  # ℓ = 1..max
    null_frac = 1.0 / n_modes_nonzero

    return NullCheckResult(
        label="uniform_oam",
        cipher_score=cipher_frac,
        null_score=null_frac,
        cipher_beats_null=bool(cipher_frac > null_frac),
        margin=cipher_frac - null_frac,
        notes=(
            f"Fractional power at predicted ℓ={predicted_l} vs uniform "
            f"distribution (1/{n_modes_nonzero}={null_frac:.3f})."
        ),
    )


# ---------------------------------------------------------------------------
# Bundle all null checks for one (observable, drive, regime) combination
# ---------------------------------------------------------------------------

def run_null_checks_for_run(peak_result, symmetry_result, radiation_result,
                              regime: str
                              ) -> Dict[str, NullCheckResult]:
    """Run the full null-check battery for one simulation run.

    Parameters
    ----------
    peak_result : PeakPositionsResult (from observables)
    symmetry_result : SymmetryOrderResult
    radiation_result : RadiationPatternResult
    regime : '3D_regime' | '4D_regime' | etc.

    Returns
    -------
    dict of NullCheckResult keyed by check label.
    """
    out: Dict[str, NullCheckResult] = {}

    # Observable 1 nulls.
    out["peaks_random_uniform"] = null_peak_positions_random_ngon(
        peak_result.peaks_u, peak_result.ngon_residual_mean,
    )

    # Observable 2 nulls.
    out["symmetry_noncipher"] = null_symmetry_order_noncipher(
        symmetry_result.spectrum_m, regime,
    )
    out["symmetry_random_vocab"] = null_symmetry_order_random_vocab(
        symmetry_result.spectrum_m, regime,
    )

    # Observable 3 null: predicted ℓ = dominant surface m (per P6 prediction).
    predicted_l = symmetry_result.dominant_m
    out["radiation_uniform_oam"] = null_radiation_pattern_uniform_oam(
        radiation_result.oam_powers, predicted_l,
    )

    return out
