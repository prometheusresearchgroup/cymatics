"""Cymatic discovery simulator package — Phase 1.

Substrate A: 2D Faraday on torus surface, with multi-layer cipher
pre-registration discipline baked in. Substrate B (3D fluid in toroidal vessel)
is queued for Phase 2.

Per `tests/test_cymatic_discovery_simulator_description.md` (locked design)
and `project_cipher_multi_layer_framework.md` (mandatory pre-registration).

Public API:
    geometry.TorusGeometry — Option A α convention
    drives — BroadbandDriveSpec, LinearAufbauDriveSpec, SingleFreqDriveSpec
    observables — PeakPositionsResult, SymmetryOrderResult, RadiationPatternResult
    cipher_layer_predictions — LOCKED_PREDICTIONS, VERDICT_GATES
    null_checks — construction-equality null battery
    substrate_a_torus_faraday — Substrate A run-and-measure
"""
from __future__ import annotations

__all__ = [
    "geometry",
    "drives",
    "observables",
    "cipher_layer_predictions",
    "null_checks",
    "substrate_a_torus_faraday",
    # Scientific-instrument upgrades (additive, 2026-05-23):
    "damping_models",       # A1: Stokes-decomposed boundary-layer damping
    "nonlinear_coupling",   # A3: Skeldon-Porter intermode coupling
    "convergence",          # B2: modal-truncation convergence helper
]
