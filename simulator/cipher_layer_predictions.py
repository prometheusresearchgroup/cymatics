"""Pre-registered cipher-layer predictions for the cymatic discovery simulator.

Per `project_cipher_multi_layer_framework.md`: every test must explicitly
declare which cipher layer it tests and what that layer's locked prediction
is, BEFORE seeing data.

This module is the simulator's pre-registration document in code form. It is
also a self-test target: predictions can be queried by the simulator's
analysis step to compare against emergent observables.

Layers (catalog from project_cipher_multi_layer_framework.md):
    LAYER_CONE_A — bandwidth / frequency-range reading
    LAYER_CONE_B — spatial / angular polyhedron reading
    LAYER_DUAL_HOURGLASS — atomic spatial geometry (combined A+B envelope)
    LAYER_BICONE — orbit-decay rendering for ℓ=0
    LAYER_GALACTIC_TOROID — ℓ≥1 rendering
    LAYER_DIMENSIONAL_TRAJECTORY — cross-regime reading via alpha
    LAYER_NESTED_TOROID — multi-scale log_10(E/eV) reading

The simulator's three observables are pre-registered against:
    peak_positions       -> LAYER_CONE_B
    symmetry_order       -> LAYER_CONE_A
    radiation_pattern    -> LAYER_CONE_B + LAYER_DIMENSIONAL_TRAJECTORY

The DRIVE choice modulates which observable is the load-bearing test:
    broadband      -> tests Cone A (which modes the substrate *self-selects*)
    linear_aufbau  -> tests dimensional-trajectory's depth-axis (whether the
                      harmonic overtone series falls out as in finding 107)
    single_freq    -> tests Cone B locking (which frequencies the substrate
                      locks onto vs K-nacci-forced expectation per F-CYM-2)

Locked predictions per Section 9 of the design doc are reproduced below.
Predictions are KEYED by (alpha_regime, drive_type, observable_kind).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from .observables import (
    LAYER_CONE_A,
    LAYER_CONE_B,
    LAYER_DUAL_HOURGLASS,
    LAYER_BICONE,
    LAYER_GALACTIC_TOROID,
    LAYER_DIMENSIONAL_TRAJECTORY,
    LAYER_NESTED_TOROID,
    OBSERVABLE_LAYER_REGISTRATION,
)


# ---------------------------------------------------------------------------
# Regime labels (tied to geometry.NAMED_PRESETS)
# ---------------------------------------------------------------------------

REGIME_3D = "3D_regime"     # alpha = 36°, r/R = 0.579, pentagonal/K-nacci
REGIME_4D = "4D_regime"     # alpha = 45°, r/R = 0.500, 24-cell/isoclinic
REGIME_BICONE = "bicone_limit"
REGIME_CANONICAL = "canonical_toroidal"
REGIME_STANDARD_DONUT = "standard_donut"


# ---------------------------------------------------------------------------
# Locked predictions per Section 9 of the design doc
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LockedPrediction:
    """One locked, pre-registered prediction.

    Attributes
    ----------
    observable : str
        One of 'peak_positions', 'symmetry_order', 'radiation_pattern'.
    regime : str
        One of REGIME_3D, REGIME_4D, REGIME_BICONE, REGIME_CANONICAL,
        REGIME_STANDARD_DONUT.
    drive : str
        One of 'broadband', 'linear_aufbau', 'single_freq'.
    cipher_layer : str
        From observables.OBSERVABLE_LAYER_REGISTRATION.
    expected : str
        Human-readable prediction text (machine-readable forms keep emerging;
        for Phase 1 the prediction is text + a tuple of allowed integers).
    expected_set : tuple
        Concrete prediction (e.g. allowed m-orders, allowed wavelength ratios).
    """
    observable: str
    regime: str
    drive: str
    cipher_layer: str
    expected: str
    expected_set: Tuple[int, ...] = ()


# Per Section 9 of the design doc (LOCKED 2026-05-20).
LOCKED_PREDICTIONS: Tuple[LockedPrediction, ...] = (
    # P1 — alpha=36°, broadband: m ∈ {3, 5} on the toroidal axis.
    LockedPrediction(
        observable="symmetry_order",
        regime=REGIME_3D,
        drive="broadband",
        cipher_layer=LAYER_CONE_A,
        expected=(
            "At alpha=36° (3D pentagonal regime), broadband drive should "
            "preferentially select Faraday modes with toroidal rotational order "
            "N in {3, 5} — matching the pentagonal / K-nacci 3D regime per "
            "[[c-potential-bandwidth-vs-metric]]."
        ),
        expected_set=(3, 5),
    ),
    # P2 — alpha=45°, broadband: m ∈ {6, 12, 24}.
    LockedPrediction(
        observable="symmetry_order",
        regime=REGIME_4D,
        drive="broadband",
        cipher_layer=LAYER_CONE_A,
        expected=(
            "At alpha=45° (4D isoclinic regime), broadband drive should "
            "preferentially select rotational order N in {6, 12, 24} — "
            "matching 24-cell vertex/face/cell counts via 4D-projection."
        ),
        expected_set=(6, 12, 24),
    ),
    # P3 — linear-aufbau drive: harmonic overtone series 2:1, 3:2, 4:3, 5:4 should fall out.
    LockedPrediction(
        observable="symmetry_order",  # interpreted as ratio series rather than single m
        regime=REGIME_3D,
        drive="linear_aufbau",
        cipher_layer=LAYER_DIMENSIONAL_TRAJECTORY,
        expected=(
            "Under linear-aufbau drive f_k = f_0 · k, successive responses "
            "should show wavelength ratios 2:1, 3:2, 4:3, 5:4 — replicating "
            "finding 107's harmonic overtone series at the substrate level. "
            "If yes, finding 107 is substrate-grounded, not model-artifact."
        ),
        expected_set=(),  # ratio series, not integer set
    ),
    # P4 — single-freq sweep, K-nacci-forcing OFF: lock-on frequencies should
    #      NOT preferentially align with K-nacci ratios per F-CYM-2.
    LockedPrediction(
        observable="symmetry_order",
        regime=REGIME_3D,
        drive="single_freq",
        cipher_layer=LAYER_CONE_A,
        expected=(
            "Under single-frequency sweep, lock-on frequencies should NOT "
            "preferentially align with K-nacci ratios (F-CYM-2 verdict at "
            "sigma=-1.987 for 2D-fluid native vocabulary). If they DO align, "
            "F-CYM-2 needs re-evaluation."
        ),
        expected_set=(),
    ),
    # P5 — alpha=36°, broadband: peak positions at n ∈ {5, 7, 11, 13} should be
    #      regular n-gon, NOT Fibonacci spiral.
    LockedPrediction(
        observable="peak_positions",
        regime=REGIME_3D,
        drive="broadband",
        cipher_layer=LAYER_CONE_B,
        expected=(
            "Peaks at counts n in {5, 7, 11, 13} should arrange as regular "
            "n-gons on the equatorial ring (per finding 105: J_5 Faraday "
            "antinodes are a regular pentagon at angles 0°, 72°, 144°, 216°, "
            "288°). Fibonacci-spiral fallback in _v13_common.py is a known "
            "v13 gap; the simulator's emergent geometry prescribes the "
            "correction."
        ),
        expected_set=(5, 7, 11, 13),
    ),
    # P6 — radiation pattern: OAM ℓ_phot tracks surface m.
    LockedPrediction(
        observable="radiation_pattern",
        regime=REGIME_3D,
        drive="broadband",
        cipher_layer=LAYER_CONE_B + "+" + LAYER_DIMENSIONAL_TRAJECTORY,
        expected=(
            "The far-field OAM-mode content should track the surface m: a "
            "surface pattern with m-fold rotational symmetry should radiate "
            "OAM ℓ_phot = m. This is the photon-shape ↔ electron-position "
            "direct mapping."
        ),
        expected_set=(),  # OAM ℓ_phot = m (set comparison, not absolute integers)
    ),
)


# ---------------------------------------------------------------------------
# Aggregate verdict gates per Section 9.2 of the design doc
# ---------------------------------------------------------------------------

VERDICT_GATES = {
    "STRONG_VALIDATION": "5/6 of P1-P6 land within prediction.",
    "MODERATE": "3-4/6 land. Cipher reads substrate partially; refinements needed.",
    "HONEST_NEGATIVE": "<3/6 land. Substrate is not a faithful C_potential analog.",
}


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def predictions_for(regime: str, drive: str) -> Tuple[LockedPrediction, ...]:
    """Return all locked predictions for a (regime, drive) combination."""
    return tuple(p for p in LOCKED_PREDICTIONS if p.regime == regime and p.drive == drive)


def summarize_for_report() -> str:
    """Render a human-readable summary of all locked predictions."""
    lines = ["LOCKED PREDICTIONS — cymatic discovery simulator", "=" * 78]
    for p in LOCKED_PREDICTIONS:
        lines.append("")
        lines.append(f"  observable: {p.observable}")
        lines.append(f"  regime:     {p.regime}")
        lines.append(f"  drive:      {p.drive}")
        lines.append(f"  layer:      {p.cipher_layer}")
        lines.append(f"  expected:   {p.expected}")
        if p.expected_set:
            lines.append(f"  expected_set: {p.expected_set}")
    lines.append("")
    lines.append("VERDICT GATES")
    for tag, desc in VERDICT_GATES.items():
        lines.append(f"  {tag}: {desc}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Multi-layer pre-registration cross-link to observables module
# ---------------------------------------------------------------------------

def observable_registration() -> Dict[str, Dict[str, str]]:
    """Re-export the observable-to-layer registration map for convenience."""
    return dict(OBSERVABLE_LAYER_REGISTRATION)
