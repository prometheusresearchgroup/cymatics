# Test Description — Engine 3 (Basilisk 3D Fluid) Per-Element Pilot, 5 Elements

**Test ID:** ENG3-PE-PILOT-5
**Date locked:** 2026-05-26 (pre-coding, pre-dispatch)
**Engine:** Engine 3 — Basilisk full Navier-Stokes 3D fluid + ENG3-EXT-CHIRALITY-V1 extractor
**Audit doc:** `Time Ledger Theory/Applications/Cymatics/audit/BUILD_LOG_engine3_fluid_2026-05-26.txt`
**Protocol:** `[Test Description First]` (measure twice, cut once) + `[Audit Protocol]`

## 1. Scope

Run Basilisk single-frequency simulations at each of the 8 unique cipher catalog modes on the disk substrate (R=0.04 m, h=0.02 m, dim=3, water). For each of the 5 pilot elements (H, C, Fe, Au, U), the per-element 3D Basilisk signature is the **post-hoc superposition** of η fields from that element's catalog subset.

This gives us:
- 8 unique mode-level Basilisk runs (covering EVERY element's catalog across all 118 elements via subset relationship)
- 5 per-element signatures computed by superposition
- Direct cross-engine comparison: Engine 1 (Chladni disk), Engine 2 (Faraday torus), Engine 3 (Basilisk fluid disk) all on the SAME 5 elements with the SAME chirality + 2D-layer observables

## 2. Inputs (LOCKED)

### 2.1 Cipher mode → disk eigenfreq mapping

Using disk Bessel eigenmodes (computed via `compute_eigenfreqs.py --R 0.04 --h 0.02`):

| Cipher (m_u, m_v) | Disk (m, n) | f_Faraday (Hz) | Status |
|---|---|---|---|
| (1, 0) | (1, 1) | 5.809 | NEW RUN needed |
| (1, 2) | (1, 2) | 12.188 | NEW RUN needed |
| (3, 0) | (3, 1) | 10.470 | NEW RUN needed |
| (3, 2) | (3, 2) | 16.077 | ✓ ALREADY HAVE (B_s1/2/3 from production sweep) |
| (5, 0) | (5, 1) | 13.759 | NEW RUN needed |
| (5, 2) | (5, 2) | 19.896 | NEW RUN needed |
| (7, 0) | (7, 1) | 16.909 | NEW RUN needed |
| (7, 2) | (7, 2) | 23.898 | NEW RUN needed |

**7 new runs to launch.** Drive amplitude amp=5.0 m/s² (matching production sweep). Single seed per mode for initial pilot; multi-seed replication is a follow-up test (ENG3-PE-PILOT-5-REPLICATION).

### 2.2 Basilisk run config

- Vessel: disk R=0.04 m, h=0.02 m
- Material: water (ρ=998, σ=0.0728, μ=1e-3)
- dim=3, duration=2.0 s, output_dt=0.025 s, maxlevel=7, out_grid_n=64
- MPI: --use-mpi --mpi-ranks 7 (BOX-1) / 15 (BOX-2) --run-timeout-s 7200
- Same patched run_faraday.py from production sweep (gotcha-basilisk-* patches applied)

### 2.3 Dispatch plan

- BOX-1 (8 hwthreads): 4 runs sequential MPI-7 — modes (1,1), (1,2), (3,1), (5,1)
- BOX-2 (16 hwthreads): 3 runs sequential MPI-15 — modes (5,2), (7,1), (7,2)
- Wall time estimate: ~80-100 min for both boxes to finish

### 2.4 Per-element catalog mapping (for post-hoc superposition)

| Element | Group | Cipher catalog | Required Basilisk runs |
|---|---|---|---|
| H | 1 | [(1,0), (1,2)] | (1,1) + (1,2) |
| C | 2 | [(1,0), (1,2), (3,0), (3,2)] | (1,1) + (1,2) + (3,1) + B_s1 (existing) |
| Fe | 3 | [(1,0), (1,2), (3,0), (3,2), (5,0), (5,2)] | above + (5,1) + (5,2) |
| Au | 4 | all 8 | all 8 |
| U | 4 | all 8 | all 8 (identical to Au — Group 4 degeneracy) |

## 3. Pre-registered predictions (LOCKED — pre-data)

### P1 (load-bearing) — Per-mode chirality emerges on Basilisk
Each of the 7 NEW Basilisk runs + the existing B condition should show non-zero L/R chirality asymmetry on the η surface, replicating the A_s1_DRY 4.21% finding across cipher modes.

**PASS** if ≥6/8 cipher-mode runs show |asymmetry| > 1% of peak (matches the per-mode chirality discovered in A_s1_DRY).
**PARTIAL** if 4-5/8.
**FAIL** if ≤3/8.

### P2 (load-bearing) — R-bias direction consistent across cipher modes
A_s1_DRY showed R > L (R-hand favored, asymmetry negative). The cipher predicts R-dominance in 3D. If this is substrate-property, R should be favored on most modes.

**PASS** if ≥6/8 modes show R > L (negative normalized asymmetry).
**PARTIAL** if 5/8.
**FAIL** if ≤4/8 (R-bias is mode-dependent, not substrate property).

### P3 (load-bearing) — Per-element superposition signatures distinguish across cipher groups
For each pilot element, compute the superposition η field from its cipher catalog subset. Compute chirality + dominant m. The 4 cipher groups (Group 1 H/He/Li/Be; Group 2 B-Ca; Group 3 Sc-La; Group 4 Ce-Og) should produce visibly distinct superposition signatures.

**PASS** if the 4 groups' superposition signatures show RMS pairwise differences > 5% of peak (groups distinguishable on 3D substrate).
**HONEST NEGATIVE** if groups look identical (3D substrate doesn't add per-group distinction beyond the 2D 4-class catalog reading).

### P4 (load-bearing) — Au vs U degeneracy on Basilisk (Group 4 internal break test)
Au and U share the same cipher catalog AND would receive the same Basilisk runs in superposition. Therefore at the catalog-superposition level, they MUST produce identical signatures by construction.

**This is a SUPERPOSITION test failure mode that's locked in advance.** Au ≠ U distinction CANNOT come from catalog superposition alone — it requires either (a) different seed responses per element (which doesn't make physical sense — same catalog = same superposition), OR (b) breaking from the "linear superposition of mode-level Basilisk runs" approach into "direct per-element multi-frequency Basilisk runs" (which would give the same answer for Au and U since they share the catalog).

**HONEST READ pre-locked**: Au=U cannot be broken at this resolution. The Group 4 internal break requires a cipher reading axis beyond (m_u, m_v) catalog — either recursive trinality at deeper m_v, K-way coupling content, time-dynamic phase signatures, OR something not yet identified. This pilot REPLICATES Engine 1's Au=U finding on Engine 3, confirming that the 3D substrate alone (with current cipher catalog vocabulary) does not break this degeneracy.

### Cluster verdict gates

- **STRONG VALIDATION**: P1 + P2 + P3 all PASS — chirality is per-mode reproducible, R-bias is substrate property, per-group distinction visible on 3D substrate
- **MODERATE**: P1 + P2 PASS — chirality reproducible with R-bias but per-group distinction weak
- **PARTIAL**: P1 PASS only — chirality emerges per mode but not consistent R-bias or per-group distinction
- **HONEST NEGATIVE**: P1 FAIL — A_s1_DRY chirality finding doesn't replicate at cipher catalog modes; either A_s1 chirality was stochastic OR cipher catalog modes specifically don't excite chirality
- **PIPELINE FAIL**: Basilisk runs fail / data unavailable

## 4. Outputs

Per Basilisk run (8 total — 7 new + 1 existing):
- `Time Ledger Theory/Cipher/v13/analyses/engine3_per_element_pilot_5elem/per_mode/mu<M>_mv<V>/` — eta_frames.nc + chirality_extraction.json + chirality_panels.png

Per element (5 total):
- `Time Ledger Theory/Cipher/v13/analyses/elements/<NNN>_<sym>/engine3_per_element_pilot/superposed_signature.png` — multi-panel render showing the post-hoc superposition with chirality observable

Aggregate:
- `Time Ledger Theory/Cipher/v13/analyses/engine3_per_element_pilot_5elem/pilot_summary.json`
- `pilot_report.md` — cluster verdict + cross-mode + cross-element rollups
- `cross_engine_comparison.png` — Engines 1, 2, 3 side-by-side per element

## 5. What this test does NOT do

- Does NOT execute multi-frequency element drives (each Basilisk run is single-frequency at one cipher mode; per-element is post-hoc superposition)
- Does NOT include the volume-helicity test (ENG3-EXT-HELICITY-V1 queued separately, requires Basilisk velocity-field output modification)
- Does NOT test elements outside the 5 pilot set (other 113 elements covered by Group membership but not individually rendered)
- Does NOT include multi-seed replication per mode (single seed only; ENG3-PE-PILOT-5-REPLICATION queued)

## 6. Compute budget

- 7 new Basilisk runs × ~20-25 min/run sequential MPI = ~80-100 min wall (split 4+3 across boxes)
- Per-element superposition compute: ~seconds per element
- Chirality extractor: ~30 sec per run × 8 = ~4 min
- Total: ~90-110 min from dispatch to all-results-extracted

## 7. Discipline anchors

- Pre-reg locked: 2026-05-26 BEFORE Basilisk runs dispatched, BEFORE extraction code modified
- Engine 3 audit: `BUILD_LOG_engine3_fluid_2026-05-26.txt`
- Parent test reference: `ENG3-EXT-CHIRALITY-V1` (the chirality extractor pre-reg)
- A_s1_DRY result: `cipher_engine3_basilisk_chirality_pilot_2026_05_26.md` (N=1, P1 PASS at 4.21%)
- Production sweep cross-reference: `[[project-basilisk-cymatics-4d-regime-pipeline-2026-05-25]]`

## 8. Honest contrarian framing

Most likely HONEST NEGATIVE failure modes (pre-locked):

1. **A_s1_DRY chirality was stochastic noise** — if our 7 new modes show chirality magnitudes that vary wildly (some 4%, some 0.1%, some 0.5%, mixed signs), the A_s1_DRY 4.21% was a one-off, not a substrate property. P1 PARTIAL or FAIL.
2. **R-bias was condition-specific** — A_s1_DRY drove (m=2, n=1). Maybe R-bias is mode-dependent and other modes show L-bias. P2 PARTIAL or FAIL.
3. **Per-element superposition doesn't add information** — the 4 cipher groups might produce superposition signatures that look similar enough that distinguishing them is noise-limited. P3 HONEST NEGATIVE.
4. **Au=U is forced by superposition** (already pre-locked in P4) — this is not a failure mode, it's an honest observation that linear superposition of catalog modes cannot break the degeneracy.
