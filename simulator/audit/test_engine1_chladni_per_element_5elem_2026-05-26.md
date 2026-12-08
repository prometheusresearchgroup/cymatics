# Test Description — Engine 1 (Chladni 2D Plate) Per-Element Pilot, 5 Elements

**Test ID:** ENG1-PE-PILOT-5  
**Date locked:** 2026-05-26 (pre-coding, pre-data)  
**Engine:** Engine 1 — `scripts/chladni_ngon_fem.py` (production-grade FEM, biharmonic clamped/membrane n-gon plate)  
**Audit doc:** `Time Ledger Theory/Applications/Cymatics/audit/BUILD_LOG_engine1_chladni_2d_plate_2026-05-26.txt`  
**Protocol:** `[Test Description First]` (measure twice, cut once) + `[Audit Protocol]`

## 1. Scope

Run Engine 1 over 5 representative elements (H, C, Fe, Au, U) using cipher's per-element predicted (m_u, m_v) mode catalog (from `per_element_signatures.json`) as the LOOKUP target. For each cipher-predicted (m_u, m_v), retrieve the plate's eigenmode with matching (m, n) labels, render its nodal pattern, run construction-equality null vs `canonical_pts_regular(m_u)`. Compare resulting nodal-geometry observable against cipher's prediction. Verdict per element + cluster verdict over the 5-element pilot.

## 2. Inputs (LOCKED)

### 2.1 Elements

| Z | Symbol | Period | Block | n distinct (m_u, m_v) | Notes |
|---|---|---|---|---|---|
| 1 | H | 1 | s | 2 | smallest cipher catalog |
| 6 | C | 2 | p | 4 | period-2 p-block; existing side-by-side at chladni_cone_prototype/ |
| 26 | Fe | 4 | d | 6 | mid-d-block |
| 79 | Au | 6 | d | 8 | heavy d-block with all 4 cipher m_u tiers (1, 3, 5, 7) |
| 92 | U | 7 | f | 10 | actinide f-block — full mode catalog incl. m_u=7 |

### 2.2 Engine configuration

- **Engine call:** `chladni_ngon_fem.py` solver
- **Plate geometry:** regular 24-gon (approximates circular plate; cipher's (m_u, m_v) maps cleanly onto circular Bessel modes (m_angular, n_radial))
- **Formulation:** `plate_clamped` (Ciarlet-Raviart mixed biharmonic with HCT C1 element) — the physically realistic Chladni boundary condition
- **Element order:** P1 (default; P2 falls back to P1 for clamped formulation per build log)
- **Mesh resolution:** `n_radial = 32` (mid-density; B1 convergence checked at run time against `n_radial = 64` for the lowest 5 modes)
- **Material:** thin steel plate (E = 200 GPa, ρ = 7850 kg/m³, ν_poisson = 0.3, h_plate = 1 mm, R = 5 cm) — conventional Chladni dimensions
- **Boundary condition:** edge-clamped with `boundary_resolution = n_radial / 2 = 16` (A5a proper clamping, not legacy corner-only)

### 2.3 Cipher prediction source

`per_element_signatures.json` `elements[Z].modes[]` field, taking each unique `(m_u, m_v)` pair as a separate eigenmode lookup target. Five elements yield 30 total (m_u, m_v) lookups (H=2 + C=4 + Fe=6 + Au=8 + U=10 = 30).

### 2.4 Mapping rule (LOCKED before any data extraction)

Cipher's `(m_u, m_v)` IS interpreted as the plate's eigenmode label `(m_angular, n_radial)`:
- m_u → angular mode order (number of azimuthal nodal lines)
- m_v → radial mode order (number of radial nodal circles)

**No drive frequency is applied.** This is a pure eigenmode lookup + nodal-pattern visualization test. The cipher's drive frequencies are NOT used in this pilot — they belong to a separate driven-resonance test which we defer until eigenmode-geometry matching is established.

## 3. Pre-registered predictions (LOCKED)

### 3.1 Per-element predictions

**P1 (load-bearing).** For each of the 30 (m_u, m_v) lookups, the plate's eigenmode at index (m=m_u, n=m_v) will exist in the computed eigenspectrum (no missing modes). PASS if all 30 modes exist; PARTIAL if ≥25/30; FAIL if <25/30.

**P2 (load-bearing).** The peak positions of the rendered eigenmode |w(x, y)| at order (m=m_u, n=m_v) form a `canonical_pts_regular(m_u)` arrangement (regular m_u-gon for the angular nodal anti-nodes), per the engine's existing F-CYM-1b VALIDATED 3/3 baseline. PASS if mean ngon_residual < π/8 across all 30 modes; PARTIAL if < π/4; FAIL if ≥ π/4.

**P3 (construction-equality null).** For each (m_u, m_v), the plate's peak arrangement matches `canonical_pts_regular(m_u)` better than:
- `canonical_pts_regular(m_u - 1)` (nearest lower n-gon)
- `canonical_pts_regular(m_u + 1)` (nearest higher n-gon)
- Fibonacci spiral
- random uniform

Beating all 4 nulls = PASS for that mode. Cluster PASS rate ≥ 80% across 30 modes = PASS for the null battery.

### 3.2 Cluster-level verdict gates

- **STRONG VALIDATION:** P1 PASS + P2 PASS + P3 PASS
- **MODERATE:** any 2 of {P1, P2, P3} PASS
- **HONEST NEGATIVE:** ≤1 of {P1, P2, P3} PASS — Engine 1 doesn't reproduce cipher's per-element predicted mode geometry at fixed-plate-geometry
- **PIPELINE FAIL:** engine errors / missing data / extractor bugs prevent extraction of any verdict — DO NOT classify as HONEST NEGATIVE

## 4. Outputs

Per element under `Time Ledger Theory/Cipher/v13/analyses/elements/<NNN>_<sym>/engine1_chladni_pilot/`:

- `eigenspectrum.json` — full computed (m, n) → eigenvalue list with frequencies
- `mode_<m>_<n>_nodal.png` — per-mode rendered |w(x, y)| nodal pattern with peaks marked
- `mode_<m>_<n>_summary.json` — per-mode: predicted m_u, plate (m, n) found, peak_count, ngon_residual, canonical_pts_regular comparison, null battery results
- `element_summary.json` — aggregated per-element: P1/P2/P3 verdicts
- `INDEX.txt`

Plus top-level aggregator under `Time Ledger Theory/Cipher/v13/analyses/engine1_chladni_pilot_5elem/`:
- `pilot_summary.json` — cluster verdict + per-element rollups
- `pilot_report.md` — human-readable cluster report

## 5. What this test does NOT do

Per discipline (`[[feedback_let_the_data_speak]]`):

- Does NOT pre-judge whether the cipher's drive frequencies excite these eigenmodes (separate test, queued after this pilot)
- Does NOT use the broken Phase 1 prototype substrate code (see `_AMENDMENT_2026-05-26_cymatic_prototype_quarantine.md`)
- Does NOT report m_u via |η|²-Fourier (the doubling bug); reports via direct nodal-line geometry of `w(x, y)` eigenvector
- Does NOT scale to 118 elements until pilot verdict is in
- Does NOT make claims about cipher reading accuracy on the basis of HONEST_NEGATIVE — that just means Engine 1's fixed-plate geometry isn't the right substrate for this cipher prediction, not that the cipher is wrong

## 6. Compute budget

- Estimated runtime per element: ~30s on local machine for n_radial=32, 24-gon, eigenvalue solver with eigsh
- Total pilot runtime: ~3 min for 5 elements + render time
- Disk: ~5 MB per element × 5 = 25 MB total

## 7. Audit chain

- This pre-reg locked: 2026-05-26
- Engine 1 audit reference: `BUILD_LOG_engine1_chladni_2d_plate_2026-05-26.txt`
- Three-engine architecture: `THREE_ENGINE_ARCHITECTURE_2026-05-26.md`
- Mirror: `prometheus_research_group/geometric_wave_compute/tests/` (canonical) + Time Ledger Theory mirror to be created after test runs

## 8. What "looking at the heat maps" reveals (the user-facing goal)

The user's curiosity is: do different elements / different cipher predictions produce visually distinct Chladni nodal patterns, and do those patterns match cipher's geometric reading of the element? The 30 PNG renders + the 5 element summaries will let us answer that directly:

- **If P2 PASSES:** every cipher-predicted m_u produces an m_u-fold symmetric Chladni pattern. The cymatic substrate honors the cipher's azimuthal mode order. Different m_u values look visibly different. Across the 5 elements, the pattern set varies.
- **If P2 FAILS:** the substrate produces something else — and the heatmaps will SHOW what something else is. That's informative even on negative.

Either result is data we use; neither is "the test failed."
