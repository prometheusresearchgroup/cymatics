# Bidirectional Nested-Torus — Stage-1 TIME-FIELD Layer Finding

**Test ID:** TLT-CYM-BIDIR-001 (time-field layer; pre-reg `audit/test_bidirectional_torus_stage1_3d4d5d_2026_06_19.md`)
**Date:** 2026-06-19
**Status:** PRELIMINARY — **time-field (scalar `SpatialSolver`) layer only.** The BASILISK fluid-expression layer (vector vortex field, true chirality, [-1] fine-structure) is NOT yet run; it may change the bidirectionality conclusion (see §Caveats).
**Engine:** `BidirectionalNestedSolver` (extended `SpatialSolver`, fidelity anchor `THEORY_CORRECTIONS_C_POTENTIAL_TIME_CURVATURE_2026_06_19.md`). Audit gate 8/8 (local + BOX-2, bit-exact reproducible).
**Run:** 96-config sweep on BOX-2, rest IC (pattern builds from the constant pulse), ~100 drive cycles, cipher angles 36/45/54°, framerates 1.0/1.707/1.750, near-field coupling. Equilibration verified (3D/4D/5D settle by ~5 cycles, back-half drift <1%, stable to 300+ cycles in calibration).

---

## Findings (outcome-agnostic)

1. **The cascade crosses both boundaries.** 3D→4D→5D fills with **~100× attenuation per boundary** (e.g. strongest config: 3D≈0.12, 4D≈9e-5, 5D≈7e-7 plateau energy). Equilibrium reached by ~5 cycles and stable. So in the time-field layer the forward cascade *does* cross the 3D→4D AND 4D→5D boundaries — already past where the prior unidirectional sims stalled (2D).

2. **Bidirectionality gives NO advantage — slightly negative.** Across all equilibrated configs, the bidirectional return path changes receiver-shell energy by **−0.1% to −6.4%** vs the unidirectional control (never positive). In a *linear* scalar near-field coupling the return path simply back-leaks a little energy; it does not constructively enhance the cascade. **This is a negative result for the bidirectionality-helps hypothesis at the time-field level.**

3. **Time-curvature stratification slightly IMPEDES the cascade.** The cipher-faithful stratified framerates (1.0/1.707/1.750) fill 5D *less* than a flat (1,1,1) control (5D gain flat-vs-stratified up to several ×). The framerate mismatch between shells reduces inter-shell transfer.

4. **Emergent swing (O2): PRESENT.** Properly resolved (~20 snapshots/cycle), the 4D shell self-organizes a phase-rocking signature — **phase variance 0.726 (within the O_C reference band 0.40–2.08), dominant azimuthal m=3 (= the 4D trinary entry count), rocking=True** — without being imposed. Consistent with the F120 rocking template at the proxy level.

5. **[-1] fine-structure: minimal (~0.2%) in the scalar layer.** Energy sits almost entirely in the [+1] large-scale capacity modes (m≤1). The fine-structure that is the bidirectional payload needs the BASILISK vector field + higher resolution.

## Verdict
**SOFT-NEGATIVE for bidirectionality in the time-field layer**, with a genuine positive on the emergent swing. The engine is correct (8/8 audit, bit-exact regression, energy-conserving), so these are real measurements of the *scalar* model — not artifacts. (Two observable defects found+fixed during analysis: the signed-flux crossing metric cancelled to ~0 — replaced with receiver plateau energy; the point-wise equilibration detector was fooled by the driven beat — replaced with a window-mean detector.)

## Caveats (load-bearing — do not over-read)
- **Scalar layer only.** Handedness/chirality, the true vortex swing, helicity, and the [-1] fine-structure live in the **BASILISK vector/fluid field** (per the 2026-06-19 decision). A *linear scalar* coupling cannot exhibit the nonlinear/resonant feedback by which bidirectionality might help. **The negative result does NOT falsify the hypothesis for the full system** — it says the linear scalar coupling doesn't show it. The BASILISK fluid layer (U6 hook ready) is the real test of O2/chirality and may change the bidirectionality conclusion.
- **Coupling form is a designed knob** (port-amplitude near-field kernel; capture/decay swept). A different coupling law could behave differently.
- Parameter ranges (capture 0.3–8, decay 0.2–1.0, drive near 3D fundamental) may not cover a regime where bidirectionality matters, if one exists.

## Next steps
1. **Wire the BASILISK fluid-expression layer** (U6 `export_time_field()` hook → fluid run inside the torus envelope) — the real test of the swing/chirality and whether bidirectionality helps in the nonlinear vortex dynamics.
2. Widen the sweep / try nonlinear coupling if pursuing the bidirectionality question further in the time-field.
3. Internal contrarian audit → external (Gemini+Grok) before any promotion.

## Provenance
- Engine: `project_prometheus/prometheus_sim/src/prometheus_sim/dynamics/bidirectional_nested_solver.py` (+ `spatial_solver.py`, `config.py`).
- Audit: `prometheus_sim/tests/test_bidirectional_nested_solver.py` (8/8).
- Sweep: `prometheus_sim/run_bidir_torus_sweep.py`; results `cym_vol_results/bidir/bidir_sweep_100cyc.json` (BOX-2 `/root/prometheus_sim/`).
- Anchors: `THEORY_CORRECTIONS_C_POTENTIAL_TIME_CURVATURE_2026_06_19.md`, `SPEC_spatialsolver_time_field_update_2026_06_19.md`.
