# Test Description — BASILISK 4D-Regime Production Run

**Test ID:** TLT-CYM-4D-001
**Pre-registered:** 2026-05-25, BEFORE running production batches.
**Phase:** 3a (BASILISK full nonlinear NS) / 3b (eta-frame extractor) / 3c (cipher comparison).
**Author:** Jonathan (direction + structural reading) + Claude (test design + code).
**Discipline anchors:** `[Test Description First]`, `[Take the Time to Get It Right]`, `[Let the Data Speak]`, `[Git History Before Building]`.

---

## 0. Overview

Production BASILISK Faraday simulations at parameters chosen to put the fluid response at the cipher's **4D-regime substrate** (Cycle 2 K=2-outer × K=3-inner LAYERED). The cipher's predictions for 4D-regime structural readings (recursive trinality, F120 rocking, force=internal-dynamic) get tested against rigorous CFD output extracted as eta frames + modal amplitudes.

**Pipeline:**
1. BASILISK Phase 3a 3D Navier-Stokes simulation on Hetzner boxes (BOX-1 8-core, BOX-2 16-core)
2. Phase 3b extractor produces eta_frames.nc (polar Bessel modal projection)
3. Phase 3c comparison pipeline (NEW) measures cipher observables, compares to LOCKED predictions
4. Verdict per pre-registered thresholds; finding doc + internal contrarian audit

**External literature anchors** (per manifest citations):
- Périnet, Juric & Tuckerman 2009 J. Fluid Mech. 635, 1-26 (square/hexagonal patterns)
- Westra, Binks & van de Water 2003 J. Fluid Mech. 496, 1-32 (monochromatic threshold)
- Edwards & Fauve 1994 J. Fluid Mech. 278, 123-148 (12-fold quasipattern)
- Kityk et al. 2005 Phys. Rev. E 72, 036209 (experimental anchor)

## 1. Parameters (LOCKED)

### 1.1 Run conditions

| Parameter | Value | Source / reason |
|---|---|---|
| Material | water (ρ=998 kg/m³, σ=0.0728 N/m, μ=1e-3 Pa·s) | Standard literature comparator |
| Vessel radius R | **0.040 m** (4 cm) | r/R=0.5 cipher 4D-regime aspect ratio (per `internal_spiral_geometry.txt` SCALE) — implemented as cylinder R; cipher reads via polar projection |
| Liquid depth h | **0.020 m** (2 cm) | h/R = 0.5; matches 4D regime preset depth ratio per Phase 1 BUILD_LOG |
| Dimension | 3 (full 3D NS) | Required for 4D-substrate cipher reading; 2D loses one spatial dim of the spiral structure |
| Duration | 2.0 s | ≥ 20 drive periods at 10 Hz (sufficient for parametric saturation) |
| Output cadence | 0.025 s | 80 frames per run (decimation; full BASILISK time-step is finer) |
| AMR maxlevel | 7 | 128³ peak resolution; ~30× the smoke run resolution; expected ~6-12 hours wall on 16-core BOX-2 |
| AMR minlevel | 4 | Standard background mesh |
| out_grid_n | 64 | 64×64 heightfield sample grid for extractor |
| Seed | 1, 2, 3 | Three independent runs per parameter point for statistical reproducibility |

### 1.2 Drive parameter sweep (production batch) — LOCKED via compute_eigenfreqs.py

Drive frequencies computed via `compute_eigenfreqs.py --R 0.04 --h 0.02`
(free-surface gravity-capillary dispersion for water disk at R=4 cm, h=2 cm).
Faraday parametric resonance at 2·ω_natural.

| Run | Drive kind | f1 (Hz) | a1 (m/s²) | f2 (Hz) | a2 (m/s²) | Box | Eigenmode target |
|---|---|---|---|---|---|---|---|
| **A** | single_freq | **8.488** | 5.0 | — | — | BOX-1 | (m=2, n=1) — f_nat=4.244 Hz; Faraday=2·f_nat |
| **B** | single_freq | **16.077** | 5.0 | — | — | BOX-1 | (m=3, n=2) — f_nat=8.038 Hz |
| **C** | two_freq | 8.488 | 3.0 | 12.732 | 3.0 | BOX-2 | Edwards-Fauve 3:2 composite at A's freq — classical 12-fold quasipattern; cipher predicts 4D-modified pattern |
| **D** | two_freq | 16.077 | 3.0 | 24.115 | 3.0 | BOX-2 | Same 3:2 ratio at B's freq; tests K=3 across freq |
| **E** | single_freq | **17.971** | 5.0 | — | — | BOX-2 | (m=4, n=2) — f_nat=8.986 Hz; higher-mode regime |

5 drive conditions × 3 seeds = 15 production runs.

BOX-1 (8 cores): 6 runs (2 conditions × 3 seeds) — ~36-72 hours estimated.
BOX-2 (16 cores): 9 runs (3 conditions × 3 seeds) — ~36-72 hours estimated (parallel speedup approximately matching the doubled core count).

### 1.3 Drive frequency derivation (NOT free parameters)

For 4D-regime, the cipher's flat-disk Bessel eigenfrequencies at R=0.04 m, h=0.02 m water are computed via the gravity-capillary dispersion `ω² = (gk + σk³/ρ) tanh(kh)` with k=α_{m,n}/R (first 5 zeros of J_m). Faraday parametric resonance occurs at 2ω.

| (m, n) | k (1/m) | ω (rad/s) | f (Hz) | Faraday drive f (Hz) |
|---|---|---|---|---|
| (0, 1) | 60.1 | 21.5 | 3.42 | 6.85 |
| (1, 1) | 95.7 | 35.0 | 5.58 | 11.16 |
| (2, 1) | 128.4 | 47.2 | 7.51 | **15.02** |
| (0, 2) | 138.0 | 50.8 | 8.08 | 16.16 |
| (3, 1) | 159.6 | 58.7 | 9.34 | 18.68 |
| ... | | | | |

(table above is illustrative; exact values computed at run-time by the driver/comparator)

**Frequency choices for the sweep** are tuned to the actual computed eigenfrequencies of the (R=4 cm, h=2 cm) water disk. The locked sweep table in §1.2 will be parameter-corrected against the dispersion calculation IN THE PRE-REG before runs launch. Values shown are placeholders; final pre-reg locks computed values.

## 2. Predictions (LOCKED before any production run)

### 2.1 Cipher observables tested

Five primary observables per run (extracted from eta_frames.nc by Phase 3c comparison pipeline):

**O_A — Dominant Bessel mode (m_dom, n_dom)**
- Cipher reading: at 4D regime, dominant Bessel mode should fall in cipher's vocabulary `{(m, n) | m ∈ {2, 3, 5, 7}, n ∈ {1, 2, 3}}`
- Specifically: K=2 outer carryover → m=2 dominant for single-freq drives tuned to m=2 resonance; K=3 inner trinality → n=1, 2, 3 sub-mode structure
- Verdict: PASS if dominant (m, n) is in cipher vocabulary; FAIL otherwise

**O_B — Recursive trinality decomposition**
- Cipher reading: at 4D regime, eta field should decompose as `2 outer macro-modes × 3 inner sub-modes per macro = 6 visible directional + 1 hidden outer coupling`
- Operationally: top-2 m values should have |A| dominance ≥ 50% of total energy; within each m, the top-3 n values should account for ≥ 60% of that m's energy
- Verdict: PASS if structure matches; FAIL if energy is spread across more than 2 macro × 3 sub bins

**O_C — F120 rocking signature**
- Cipher reading: at 4D regime, the dominant mode should TIME-VARY between two configurations (the "matter-R cone ↔ matter-L cone" rocking from F120 spec), with amplitude ratio ~0.032 in c-ratio
- Operationally: compute the time-autocorrelation of the dominant modal amplitude phase angle; cipher predicts a periodic phase reversal with period τ_rock related to the drive freq
- Verdict: PASS if rocking signature has period within ±10% of cipher prediction; FAIL otherwise

**O_D — Symmetry order of |η|²**
- Cipher reading: at α=45° (4D regime) the cipher predicts `m_symmetry ∈ {2, 4, 6}` (even, reflecting K=2 outer × inner trinality factor of 3); NOT odd m
- Operationally: Fourier of |η(x, y)|² at the final-time snapshot in the (x, y) plane; report dominant azimuthal symmetry m
- Verdict: PASS if dominant m is even and in {2, 4, 6}; FAIL otherwise

**O_E — Radiation/OAM ℓ pattern**
- Cipher reading: at 4D regime, the radiation pattern should carry ℓ_OAM = K=2 = 2 (cipher's K=2 outer at 4D)
- Operationally: compute the OAM spectrum from the in-plane velocity field at the final time; report dominant ℓ
- Verdict: PASS if dominant ℓ_OAM = 2; FAIL otherwise

### 2.2 Per-observable verdict threshold

| Verdict | All-5 observable PASS rate |
|---|---|
| LOAD-BEARING POSITIVE | 5/5 observable PASS across ≥ 4 of 5 drive conditions (high statistical anchor) |
| PASS | 4/5 observable PASS across ≥ 3 of 5 drive conditions (moderate anchor) |
| SOFT-CONSISTENT | 3/5 PASS at any condition; framework partially confirmed |
| HONEST_NEGATIVE | < 3/5 PASS at all conditions; cipher's 4D-regime reading does not survive empirical test |
| CATEGORY-MISMATCH | extracted modes wildly outside cipher vocabulary |

### 2.3 Per-observable pre-registered prediction summary

| O | Cipher prediction | Standard physics expectation | Discriminator |
|---|---|---|---|
| O_A | (m, n) ∈ {(2,1), (2,2), (3,1), (3,2), (5,1)} | Dispersion-driven; any mode in drive range | Cipher predicts SPECIFIC m values |
| O_B | 2 macro × 3 sub structure | Generic many-mode parametric | Cipher predicts BIMODAL macro |
| O_C | Time-varying phase rocking | Steady mode lock-in | Cipher predicts TIME-VARYING phase |
| O_D | Even m_symmetry (K=2 outer) | Could be even or odd | Cipher predicts EVEN |
| O_E | ℓ_OAM = 2 | Dispersion-driven; any ℓ | Cipher predicts ℓ=2 specifically |

## 3. Falsifier

The test fails the cipher's 4D-regime structural reading if:
- All 5 observables FAIL at all 5 drive conditions (HONEST_NEGATIVE), OR
- Dominant modes are systematically OUTSIDE cipher vocabulary (CATEGORY-MISMATCH)
- F120 rocking signature is absent at all drive conditions (specific F120 falsifier)
- Symmetry order is consistently ODD (against K=2 outer prediction)

## 4. Discipline

1. **BLIND-ish extraction**: BASILISK runs use literature-anchored physics; no cipher-specific tuning of fluid params. Drive frequencies are tuned to eigenfrequencies of the (R, h) disk, computed from standard dispersion, NOT from cipher predictions. The cipher's predictions are about WHICH modes dominate when, not about WHICH modes physically exist.
2. **Pre-reg locked before code**: this document is the locked design. Any change requires a new test description doc.
3. **Three seeds per condition**: statistical robustness; verdict requires consistency across seeds.
4. **All 15 runs reported**, including failures.
5. **Literature anchor validation**: at least one run (E, two-freq 3:2) should reproduce Edwards-Fauve 12-fold quasipattern within standard tolerance. If E fails to reproduce literature, the simulation pipeline itself is suspect and other verdicts are quarantined.
6. **Multi-resolution k-way reading**: per the open K-way primacy thread (`analyses/cipher_internal_topology_k_way_primacy_thread_2026_05_25.md`), report pair-coupling AND triple-coupling decompositions; both are valid cipher readings at different resolutions.

## 5. Pipeline implementation requirements

Required code (some exists, some new):

| Component | Status | Required for this test |
|---|---|---|
| BASILISK driver `--prod-run` mode | ✅ ADDED 2026-05-25 | Yes — production CLI |
| Phase 3b `extract_eta_frames.py` | ✅ Patched 2026-05-25 (empty-frame handler) | Yes — eta frame extraction |
| Phase 3c comparison pipeline (`compare_eta_to_cipher.py`) | ⏳ NEW — to be built | Yes — measures O_A through O_E and applies verdict thresholds |
| Multi-box orchestration script (`orchestrate_4d_regime_sweep.sh`) | ⏳ NEW — to be built | Yes — dispatches 15 runs across BOX-1 + BOX-2 with progress monitoring |
| Drive-frequency eigenmode calculator | ⏳ NEW — to be built (per §1.3) | Yes — computes f_drive values for the (R, h) disk before runs launch |
| BOX-2 BASILISK install | ⏳ In progress 2026-05-25 | Yes — required to run BOX-2 portion |

## 6. Reproducibility parameter table

| Item | Source / location |
|---|---|
| Pre-reg doc (this) | `tests/test_basilisk_4d_regime_production_2026_05_25.md` |
| Locked sweep config | Section §1.2 above |
| Driver | `scripts/basilisk_driver/run_faraday.py` (prod-run mode) |
| Extractor | `scripts/basilisk_driver/extract_eta_frames.py` |
| Comparison pipeline | `scripts/basilisk_driver/compare_eta_to_cipher.py` (to build) |
| Orchestrator | `scripts/orchestrate_4d_regime_sweep.sh` (to build) |
| BOX-1 | root@5.78.189.153 (BASILISK 25-02 installed) |
| BOX-2 | root@<BOX2_IP> (BASILISK install pending) |
| Output root | `/root/basilisk_runs/` (per-box) |
| Result aggregation | `analyses/basilisk_4d_regime_2026-05-25/` |

## 7. Contrarian audit (internal, pre-run)

1. **Five observables × five drive conditions = 25 individual PASS/FAIL points.** With 5/25 = 20% chance rate under null hypothesis, expected accidental PASS count = 5. The verdict thresholds (5/5 across 4/5 conditions = 20/25 ≥ 80%) require pattern matching, not just point matching. This is a conservative threshold.

2. **Drive-frequency tuning to eigenfrequencies is NOT cipher-specific** — it's standard Faraday physics. Cipher's predictions are about which modes dominate, not which exist.

3. **The 4D regime aspect ratio (r/R = 0.5)** is implemented as cylinder R for BASILISK (which doesn't simulate a torus). The cipher reading is in the polar projection + modal basis; geometry is BASILISK-natural cylinder.

4. **F120 rocking observable (O_C)** has the weakest operational definition — needs sharper specification of "rocking period" before runs.

5. **Literature anchor validation (Edwards-Fauve 12-fold quasipattern at condition E)** is the pipeline-validity check. If it fails, cipher verdicts are suspended.

6. **AMR maxlevel=7 may be insufficient at the highest drive amplitudes**. Convergence study recommended before production batch — but expensive. Defer to post-batch if specific runs show resolution issues.

## 8. Hand-off and next steps

1. Complete BOX-2 BASILISK install
2. Build drive-frequency eigenmode calculator + freeze §1.2 sweep with computed values
3. Build comparison pipeline (`compare_eta_to_cipher.py`)
4. Build orchestrator (`orchestrate_4d_regime_sweep.sh`)
5. Dry-run on a single (A, seed 1) on BOX-1: validate full pipeline end-to-end including comparison
6. Launch full 15-run sweep
7. Monitor + collect results
8. Run comparison pipeline → verdict per observable per condition
9. Write finding doc + internal contrarian audit
10. External audit when API restored

## 9. References

- `cipher_v13/internal_spiral_geometry.txt` — 4D mapping + STRUCTURAL CLARIFICATIONS section
- `cipher_v13/findings/10_m034_m035_m036_decomposed_qcd_cluster.md` — decomposed cipher readings at 4D substrate
- `cipher_v13/analyses/cipher_internal_topology_k_way_primacy_thread_2026_05_25.md` — open K-way primacy thread
- `Time Ledger Theory/Applications/Cymatics/audit/BUILD_LOG_PHASE_1.txt` — Phase 1 build context
- `scripts/basilisk_driver/INSTALL.md` — BOX install procedure
- Périnet 2009 / Westra 2003 / Edwards-Fauve 1994 / Kityk 2005 — literature anchors
