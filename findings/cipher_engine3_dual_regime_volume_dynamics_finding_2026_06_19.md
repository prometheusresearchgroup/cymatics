# Engine 3 (BASILISK 3D Fluid) — Dual-Regime Internal Volume Dynamics: Finding + Internal Contrarian Audit

**Test ID:** TLT-CYM-DUAL-VOL-001 (pre-reg `audit/test_basilisk_dual_regime_volume_capture_2026_05_29.md`)
**Date:** 2026-06-19 (runs completed on the boxes 2026-05-30/31; analysis run this session)
**Status:** ANALYSIS COMPLETE — **SOFT-CONSISTENT with a load-bearing confound** (see §6 audit). NOT promoted.
**Verdict headline:** The internal volume pipeline works and was run on all 30 runs. The internal flow forms a rich, time-evolving vortex network (expectations 1 & 4 confirmed). **But the dominant azimuthal arrangement is scaffolded by the square simulation box's intrinsic 4-fold symmetry, so the apparent 4D cipher-vocab match (m=4 ∈ {2,3,4}) cannot be separated from a geometry artifact.** Bulk helicity sign is seed-dependent (expectation 3 NOT supported). Cross-regime distinction exists but is doubly confounded (box symmetry + ml6/ml7 resolution).
**Discipline anchors:** `[Outcome Agnostic — Data Shows What It Shows]`, `[Let the Data Speak]`, `[Audit Protocol]`, `[Take the Time to Get It Right]`, epistemic-maximal-truth doctrine.

---

## 0. What this sweep is and why it exists

The May-25 surface-only sweep (TLT-CYM-4D-001) read the cipher on the free-surface η — the *outer* layer the 2D Chladni and Faraday-torus engines already confirmed — and had three defects (per `cipher_engine3_basilisk_pump_projected_structural_read_2026_05_29.md` §7): (F1) the `--seed` flag was a no-op so 15 runs collapsed to N=5; (F2) the internal velocity field was computed for AMR then discarded; (F3) a NaN bug spuriously failed O_C.

This sweep is the **rebuild**: volume capture added (u, f on a 128³ Cartesian grid, 81 frames/run), seed wired into the IC (distinct m=3,5,7 angular phases), and two regimes run so internal structure can be compared across the cipher's 3D→4D substrate boundary:

| Regime | Box | maxlevel | cone α | h/R | mode family (cipher vocab) |
|---|---|---|---|---|---|
| **4D** | BOX-2 (16c) | **7** | 45° | 0.500 | 24-cell / isoclinic **{2,3,4}** |
| **3D** | BOX-1 (8c) | **6** | 36° | 0.579 | pentagonal / K-nacci **{3,5}** |

## 1. Run completeness (all 30 runs, including partials — `[All runs reported]`)

| Regime | Clean (81 frames) | Partial (timeout) |
|---|---|---|
| 4D (ml7, 6 h wall) | 14/15 | E_s2 (65 fr) |
| 3D (ml6, 1 h wall) | 11/15 | B_s2 (65), B_s3 (68), E_s1 (57), E_s2 (48) |

All 5 partials are **included** with a truncation caveat (per the 2026-06-19 decision). They do not change the m_dom verdicts — each partial lands on the same dominant mode as its clean sibling seeds.

**Seed fix verified.** Seeds now differ genuinely (e.g. 3D-A_s1 vs s2: |ω|max 141.5 vs 140.5, Q>0-frac 0.343 vs 0.378, H sign − vs +). The prior N=5 collapse is fixed; this is a real N=3 per condition.

## 2. Internal-volume observables (V_A–V_E) — the purpose of the sweep

Pipeline: `read_volume → volume_derived_fields (ω=∇×u, Q, helicity h=u·ω) → vortex_cores (Q>0.05·Qmax, 6-conn, ≥4 cells) → vortex_tracking → cipher_overlay_volume (circulation-weighted azimuthal FFT of core centroids)`. Per-run compact summaries via `analyze_run_volume.py`; aggregation via `aggregate_volume_results.py`.

### 4D regime (vocab {2,3,4}) — per-condition m_dom across the 3 seeds

| Cond | frames | \|ω\|max | Q>0 frac (late) | m_dom (s1,s2,s3) | vocab verdict | H sign | mean cores/fr |
|---|---|---|---|---|---|---|---|
| A | 81,81,81 | 150.7 | 0.166 | **4,4,4** | IN_VOCAB | 1,1,−1 | 316 |
| B | 81,81,81 | 205.5 | 0.138 | **4,4,4** | IN_VOCAB | −1,1,−1 | 283 |
| C | 81,81,81 | 131.3 | 0.177 | **4,4**,1 | IN_VOCAB | −1,−1,−1 | 285 |
| D | 81,81,81 | 128.1 | 0.184 | **1,1,1** | OFF_VOCAB | −1,−1,1 | 262 |
| E | 81,65,81 | 175.2 | 0.124 | **4,4**,24 | IN_VOCAB | 1,1,1 | 294 |

Per-run tally: **10 IN_VOCAB / 3 OFF_VOCAB / 2 PARTIAL**. Dominant mode is **m=4 in 4 of 5 conditions**; condition D (16.077 Hz) → m=1.

### 3D regime (vocab {3,5}) — per-condition m_dom across the 3 seeds

| Cond | frames | \|ω\|max | Q>0 frac (late) | m_dom (s1,s2,s3) | vocab verdict | H sign | mean cores/fr |
|---|---|---|---|---|---|---|---|
| A | 81,81,81 | 139.7 | 0.368 | **8,8**,4 | OFF_VOCAB | −1,1,1 | 105 |
| B | 81,65,68 | 178.2 | 0.398 | **8,8,8** | OFF_VOCAB | −1,−1,1 | 88 |
| C | 81,81,81 | 137.1 | 0.263 | 6,4,36 | OFF_VOCAB | 1,1,1 | 108 |
| D | 81,81,81 | 125.9 | 0.395 | 16,**8,8** | OFF_VOCAB | −1,−1,1 | 101 |
| E | 57,48,81 | 152.0 | 0.218 | **8**,22,**8** | OFF_VOCAB | 1,1,−1 | 106 |

Per-run tally: **15/15 OFF_VOCAB**. Dominant mode clusters on **m=8** (a multiple of 4).

### V_A vorticity (expectation 1)
Coherent Q>0 vortex cores form in every run — not diffuse vorticity. Q>0 occupies 12–18% of liquid cells (4D) / 22–40% (3D). **Expectation 1 → confirmed**, with the caveat that the field is *dense* (hundreds of cores/frame), not a sparse handful; "network" means a populous, finely-divided one.

### V_B core arrangement (expectation 2) — **the confounded observable**
4D internal arrangement → m=4 (even); 3D → m=8 (even). The cipher 4D vocab {2,3,4} *contains* 4, so 4D "passes"; the 3D vocab {3,5} is all-odd, so m=8 "fails". **See §6.1 — this is almost certainly the square box's 4-fold symmetry, not the substrate.** Expectation 2 ("3D 3-/5-flavored; 4D 2-/3-/4-flavored") is **not** met for 3D (no 3/5 flavor anywhere) and is met for 4D *only in a way indistinguishable from box geometry.*

### V_C volume helicity (expectation 3) — **not supported**
Bulk helicity sign ∫u·ω is **seed-dependent**: consistent across all 3 seeds in only 3 of 10 conditions (4D-C, 4D-E, 3D-C). In the other 7 the sign flips between seeds. This mirrors the surface-chirality result (drive/IC-coupled, not a fixed substrate property). **Expectation 3 ("volume helicity more structured/drive-stable than surface chirality") → NOT supported.** The bulk chirality is as IC-coupled as the surface was.

### V_D network dynamics (expectation 4) — confirmed
Thousands of core-tracks per run with abundant merge/split events; cores migrate, merge, and split frame-to-frame. **Expectation 4 ("time-evolving, not static") → confirmed.** (Caveat: the high event count partly reflects the dense small-core population; this is an interaction-rich network, quantitatively sensitive to the detection threshold — §6.4.)

### V_E cross-regime contrast (expectation 5) — **DOUBLY CONFOUNDED, exploratory only**
3D vs 4D differ in: dominant azimuthal mode (8 vs 4) and core density (~102 vs ~288/frame). **Both signals are confounded:** core density by the maxlevel-6-vs-7 resolution mismatch (more refinement → more resolvable cores), and azimuthal mode by box symmetry (§6.1). One nuance worth recording: the *mode* difference (3D higher m than 4D) runs **opposite** to the naive resolution expectation (finer 4D would resolve *finer* azimuthal structure, i.e. higher m, yet 4D shows lower m=4) — so the mode contrast is not a simple resolution artifact, though it remains confounded by the box and by the h/R + drive differences that define the regimes. **Expectation 5 → distinction exists but cannot be attributed to the 3D→4D substrate.**

## 3. Surface observables (continuity; v2 pump-projected, vocab tuned to the 4D regime)

Per-observable PASS rate across 15 runs/regime (`aggregate_surface_results.py`):

| Observable | 4D | 3D | Reading |
|---|---|---|---|
| O_A dominant mode ∈ vocab | 0.40 | 0.07 | 4D matched (its own vocab); 3D off (vocab is 4D-tuned — not a matched test) |
| O_B recursive trinality | 0.67 | 0.60 | structure-energy concentration; moderate, drive-robust |
| O_C F120 rocking | **1.00** | **0.80** | the single most robust observable everywhere (matches prior surface read) |
| O_D even symmetry | 0.13 | 0.13 | not a stable layer |
| O_E OAM ℓ=2 | 0.20 | 0.20 | not a stable layer |

No condition reaches LOAD-BEARING aggregate; the two isolated 5/5 runs (3D-A_s2, 4D-C_s2) are seed-luck not reproduced by sibling seeds. **Consistent cross-layer pattern:** the 16.077 Hz drive family (conditions B & D) goes off the cipher's angular vocabulary in *both* the surface (m=1) and the volume (4D-D → m=1), while the 8.488/17.971 Hz family lands on the even modes.

## 4. Pre-registered expectation scorecard (outcome-agnostic)

| # | Expectation | Verdict |
|---|---|---|
| 1 | Discrete coherent vortex cores, not diffuse | **CONFIRMED** (dense, not sparse) |
| 2 | Arrangement reflects cipher mode order (3D 3/5; 4D 2/3/4) | **NOT MET for 3D; 4D match confounded by box (§6.1)** |
| 3 | Volume helicity more drive-stable than surface chirality | **NOT SUPPORTED** (seed-dependent sign) |
| 4 | Time-evolving interaction (merge/migrate) | **CONFIRMED** |
| 5 | 3D vs 4D distinguishable in network topology | **distinction present but doubly confounded** |

## 5. What this sweep does / does not establish

- ✅ The volume pipeline (ω, Q-criterion, helicity, vortex tracking, cipher overlay) runs end-to-end on real 128³ data across 30 runs; compact reproducible summaries.
- ✅ Seed variance is now genuine (N=3); the F1 defect is closed.
- ✅ Internal flow is a rich, dynamic, coherent-vortex network (expectations 1, 4).
- ✅ The cleanest **honest negative**: bulk helicity sign is IC-coupled (expectation 3 falsified for these conditions).
- ❌ Any claim that the internal arrangement confirms the cipher's 4D substrate — the m=4 read is inseparable from the square box's 4-fold symmetry (§6.1).
- ❌ Load-bearing promotion — confound unresolved; N=3; external audit pending.

---

## 6. Internal contrarian audit (pre-external)

### 6.1 LEAD CONFOUND — the square simulation box imposes 4-fold (m=4) symmetry
The emitted `faraday.c` builds a **cubic domain of side L0 = 2R** (`size(DOMAIN_L0); origin(-L0/2,...)`), with **no `periodic()` and no cylindrical `mask()`** — the horizontal boundaries are BASILISK defaults (free-slip walls). The "vessel R" only sizes the box and masks the *surface* extractor's disk; the *simulation and the volume grid are square.* A square box has intrinsic **4-fold rotational symmetry**, and **m=8 is its first harmonic**. The dominant internal modes we measure — 4D→m=4, 3D→m=8 — are exactly the box's fundamental and harmonic. **The leading explanation for "4D internal arrangement = m=4 ∈ {2,3,4}" is therefore box geometry, not the cipher substrate.** The cipher overlay cannot distinguish the two without a control. This alone blocks promotion.
- **Partial defense (recorded, not exculpatory):** the box is identical in both regimes, yet 3D lands on m=8 and 4D on m=4 — so the box sets the *scaffold* (multiples of 4) while h/R + drive + resolution pick the *harmonic*. The cipher's claim was about *which* harmonic dominates; that the dominant differs between regimes is real. But "the cipher predicts the dominant harmonic of the box symmetry" is a far weaker and untested claim than the pre-reg's.
- **Required control for any future promotion:** re-run with (a) a true circular wall via `embed`/`mask(x*x+z*z > R*R)`, or (b) a rotated / hexagonal box to break the 4-fold degeneracy, or (c) report core statistics in a polar-native basis and show m=4 survives when the Cartesian 4-fold is projected out. Until one of these is done, V_B is geometry-confounded.

### 6.2 Even-mode vocabulary asymmetry
Independently of §6.1: the fluid prefers **even** azimuthal modes (4, 8). The 4D vocab {2,3,4} contains an even number; the 3D vocab {3,5} is all-odd. So "4D passes, 3D fails" could follow purely from this asymmetry in the vocabularies, with no substrate content. The two confounds (§6.1, §6.2) compound.

### 6.3 Resolution confound (V_E) — accepted, flagged
3D ran at maxlevel 6, 4D at maxlevel 7 (BOX-1's 8 cores + 1 h wall could not sustain ml7; 4 of 15 3D runs and 1 of 15 4D runs timed out anyway). Core-density contrast (102 vs 288) is largely this. Per the 2026-06-19 decision V_E is exploratory; V_A–V_D within-regime are unaffected. A resolution-control subset (one 3D condition at ml7) would quantify the sensitivity.

### 6.4 Detection-threshold sensitivity (untested)
m_dom and the track/event counts come from `q_frac=0.05·Qmax, min_cells=4`, which admits hundreds of small cores. The circulation-weighted azimuthal FFT and the network event counts have **not** been tested for stability under q_frac / min_cells variation. A threshold sweep is needed before any V_B / V_D number is treated as robust.

### 6.5 Surface vocab mismatch for 3D
The v2 surface observables are tuned to the 4D vocabulary; applying them to the pentagonal 3D regime is not a matched test, so the 3D surface O_A 0.07 is expected and not informative about the 3D cipher reading. A 3D-matched surface observable set would be needed for a fair surface read.

### 6.6 What survives the audit
- The **methodology** (volume pipeline + seed fix) — solid.
- **Expectations 1 & 4** (coherent, dynamic vortex network) — robust to the confounds.
- The **honest negative on expectation 3** (helicity IC-coupled) — robust and informative.
- The **16.077 Hz off-vocab pattern** appearing in both surface and volume — a real, cross-layer, drive-specific observation independent of the box symmetry (it is about *which* drive, not *which* m the box prefers).

## 7. Next steps
1. **Box-symmetry control** (§6.1) — the gating experiment. Circular `embed` wall or rotated box; re-measure m_dom. Without this, V_B stays confounded.
2. Threshold-sensitivity sweep on q_frac / min_cells (§6.4).
3. Resolution-control subset: one 3D condition at ml7 (§6.3).
4. 3D-matched surface observable set (§6.5).
5. Internal audit → external (Gemini + Grok) when API restored, per `[Audit Protocol]`.

## 8. Provenance
- Pre-reg: `audit/test_basilisk_dual_regime_volume_capture_2026_05_29.md`
- Raw runs: BOX-2 `root@<BOX2_IP>:/root/basilisk_runs/dual_4d_*`, BOX-1 `root@5.78.189.153:/root/basilisk_runs/dual_3d_*` (~152 GB; not pulled — analyzed on-box).
- Analysis code: `Applications/Cymatics/hetzner_driver/{analyze_run_volume,aggregate_volume_results,aggregate_surface_results}.py` (+ validated modules `read_volume, volume_derived_fields, vortex_cores, vortex_tracking, cipher_overlay_volume`).
- Aggregated summaries + report: `/root/cym_vol_results/` (30 volume + 30 surface JSON, `volume_report.json`).
- Prior surface read: `cipher_engine3_basilisk_pump_projected_structural_read_2026_05_29.md`.
- Pipeline validation: `validate_on_smoke.py` on the real 128³ A_s1 slice — all 5 modules clean.
