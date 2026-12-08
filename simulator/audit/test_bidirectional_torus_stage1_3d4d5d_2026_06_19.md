# Test Description — Bidirectional Nested-Torus, Stage 1 (3D→4D→5D)

**Test ID:** TLT-CYM-BIDIR-001
**Date:** 2026-06-19
**Status:** PRE-REGISTERED — DRAFT FOR APPROVAL. Predictions locked BEFORE any run, per `[Test Description First]`, `[Outcome Agnostic]`.
**Fidelity anchor:** `Cipher/v13/THEORY_CORRECTIONS_C_POTENTIAL_TIME_CURVATURE_2026_06_19.md` (choices cite a Correction #).
**Builds on / supersedes:** surface-only TLT-CYM-4D-001; box-confounded TLT-CYM-DUAL-VOL-001 (`cipher_engine3_dual_regime_volume_dynamics_finding_2026_06_19.md`). Fixes the box artifact (embedded torus) AND the wrong-domain error (C_potential = time-field, not spatial).
**Engine:** HYBRID — extended `SpatialSolver` (time-field; `SPEC_spatialsolver_time_field_update_2026_06_19.md`) + BASILISK embedded-torus fluid (expression). BOX-2 (16 cores).

## 1. Motivation & the one question
Prior cascade sims (sim003 v7/v8) were **unidirectional** and **stalled at 2D — never crossed a boundary.** The untried variable is **bidirectionality** (the mirror/anti-pair return path, Corr 3,5). With C_potential as a **time-curvature** (Corr 1) and the tube as the **energy-capacity envelope** (Corr 2):

> **Does a constant pulse at the 3D source produce overflow that crosses 3D→4D (and 4D→5D) via bidirectional near-field coupling, and does 4D then self-organize emergently into the swinging internal geometry (F120 rocking)?**

No prior run attempted bidirectional coupling — either outcome is a first result.

## 2. The emergent / parametric line (READ FIRST)
- **PARAMETRIC (imposed input geometry, per Corr 6 / §0.1 of the spec):** the **entry points** where the pulse and the inter-shell overflow inject, following each dimension's internal C_potential topology — **3D = 2 entries (L-hand/R-hand, binary); 4D = 3 (trinary); 5D = 3 @120° (per its topology).** A sim can't discover entry geometry from nothing; we set it. Overflow into a shell injects at **that destination shell's** entries, following **its** topology (3D→4D enters at 4D's trinary; 4D→5D at 5D's entries).
- **EMERGENT (measured, never imposed):** the swing, the cascade/overflow dynamics, per-shell organization, chirality. These are what we test.

## 3. Configuration (LOCKED)
### 3.1 Three shells (5D INCLUDED — it is the required overflow sink for 4D; Corr 5)
| Shell | α | r/R | framerate c₀ | parametric entries | role |
|---|---|---|---|---|---|
| **3D** | 36° | 0.579 | 1.000 | **2 @180°, ±36° (L/R binary)** | source / Cycle-1 pulse |
| **4D** | 45° | 0.500 | 1.707 | **3 trinary, 45° stagger (2 main+1 internal)** | expression / Cycle-2 swing |
| **5D** | ~54° (proposal) | ~0.421 | 1.750 | **3 @120°** | overflow sink (so 4D reads true) |

- Embedded **torus** per shell (`embed.h`, `(√(x²+z²)−R)²+y²−r²`) — **no square box, no shared wall.** Liquid-**full** each shell ⇒ **energy equilibrium ASSUMED met** (Corr 2,4): overflow is **continuous expression**, not fill-then-spill.
- **Mirror plane** within each shell (Corr 3): [+1] energy-capacity / [-1] frequency-fine-structure; matter↔anti-pair across the plane.
- **Bidirectional near-field coupling** (Corr 5): decaying kernel across gaps; decay length = decoherence depth-bound. **No shared boundary.**
- Exact R, r, gap, decay length, capture fraction, mirror-plane orientation → frozen in the locked-config appendix after the solver is built + validated.

### 3.2 Drive (Corr 4)
**Constant continuous pulse** at the 3D entries — never gated. Carrier from framerate ratio; absolute value by CFL, frozen pre-launch. Bounding **emergent** (in-shell γ + near-field decay + assumed-equilibrium expression). **No imposed swing.**

### 3.3 Numerics
- Time-field: extended `SpatialSolver` (framerate, bidirectional, constant_pulse, 3-shell near-field, parametric entries).
- Fluid: BASILISK **maxlevel 8–9** — to resolve the **[-1] fine-structure** (Corr 3: low res blurs it into a "combined object" — the payload), all shells **matched maxlevel** (fixes prior ml6/ml7 confound). Long duration (multi-day OK). ≥3 seeds (verify genuine variance post-run).

## 4. Observables (LOCKED)
- **O1 — Boundary crossing (PRIMARY):** sustained net time-averaged energy transfer 3D→4D (and 4D→5D) across the near-field gaps.
- **O2 — Emergent swing:** does the 4D dominant mode develop the F120 phase-rocking *without imposition*? Statistic + reference template = the earlier O_C read (`reprojected_modal_observables.py`: dominant-mode phase-diff variance; reference 0.40–2.08, mean-drift <0.2; m=1 dipole-tilt rocking).
- **O3 — Time-field not spatial-forcing (DISCRIMINATOR):** crossing/swing arise with a geometrically static container, forced only by the constant pulse + time-curvature (AB/lensing signature).
- **O4 — [-1] fine-structure:** sub-mode structure resolvable at ml8–9 that blurs at low res.
- **O5 — Sink necessity:** 4D internal dynamics with 5D present vs absent (see C-NO5D) — does the sink change 4D's reading?

## 5. Pre-registered expectations (OUTCOME-AGNOSTIC hypotheses)
1. Bidirectional coupling **crosses** 3D→4D (and 4D→5D); unidirectional control does not. [core test]
2. 4D **self-organizes the swing** (emergent), matching the reference template's character.
3. Crossing+swing are **time-field-driven** (survive O3).
4. [-1] fine-structure expresses at ml8–9.
5. The 5D sink **materially changes** 4D's dynamics vs no-sink (validates Corr 5 sink necessity).

## 6. Controls (mandatory)
- **C-UNIDIR:** `bidirectional=False` ⇒ must **reproduce the stall** (proves bidirectionality is the active ingredient).
- **C-FLATTIME:** no time-curvature (`apex off`/framerate=1 everywhere) ⇒ crossing/swing should NOT appear (proves the time-field does the work).
- **C-SPATIALPUSH:** force the swing by spatial forcing only ⇒ if the swing *only* appears here, O2/O3 are artifacts (box-symmetry lesson generalized).
- **C-NO5D:** drop the 5D sink ⇒ expect distorted/reflected 4D dynamics (validates why 5D must be present).
- **C-EMBED:** torus embed removes the m=4 square-box artifact (azimuthal arrangement must no longer lock to 4/8).

## 7. Falsifiers
- No sustained 3D→4D transfer at any pulse amplitude → cascade stalls *even bidirectionally* (a real negative).
- Swing only under C-SPATIALPUSH → not a time-field effect.
- Fine-structure changes qualitatively with maxlevel without converging → resolution artifact.

## 8. Discipline & honesty
Emergent dynamics / parametric input-geometry (Corr 7, §2). All runs incl. controls + failures reported. Grounding tiers: 3D geometry LOCKED; 4D angle COMPUTED-EXACT; 4D internal-coil + 5D (angle/turns/entries) = PREDICTED/HYPOTHESIS; overflow expression-strength = designed knob (swept). Internal contrarian audit → external (Gemini+Grok) before any promotion.

## 9. Provenance & hand-off
- Anchors: `THEORY_CORRECTIONS_C_POTENTIAL_TIME_CURVATURE_2026_06_19.md`; `SPEC_spatialsolver_time_field_update_2026_06_19.md`.
- Swing reference: `cipher_engine3_basilisk_oc_rocking_reprojection_2026_05_29.md` + `reprojected_modal_observables.py`.
- Geometry: `geometry.py`, `torus_eigenmodes.py` (surface≠volume modes; drive is pulse-based, not resonance-tuned).
- **Stage 2 (post Stage-1):** run **both nesting trajectories in parallel** (size-shrinks-inward vs expression-grows-outward — the two reads of the bidirectional mirror); refine 5D angle/turns.
- **Locked-config appendix** (exact R/r/gap, pulse freq+amp, decay length, capture fraction, mirror-plane orientation, dt, maxlevel, seeds) frozen in this file BEFORE launch, after the SpatialSolver update is built + validated per its spec §2.

**Nothing is built or run until this pre-registration and the solver spec are approved.**
