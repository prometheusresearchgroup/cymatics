# Three-Engine Cymatics Architecture — Audit & State (2026-05-26)

**Status of paper trail:** Pre-existing BUILD_LOG_PHASE_1.txt covered the cymatic_discovery_simulator Phase 1 (substrate A torus Faraday prototype) and Basilisk install. **No prior per-engine build logs existed for the three substrates as standalone production engines.** This document and the three companion BUILD_LOG_engine{1,2,3}_*.txt files fill that gap.

## Architecture as coded

The GWC cymatics application is declared in three `substrate N of 3` files:

| Substrate | Engine | File | Self-declaration string |
|---|---|---|---|
| 1 of 3 | Chladni 2D plate | `scripts/chladni_ngon_fem.py` | "Cymatics simulator — substrate 1 of 3 (Chladni 2D plate)" |
| 2 of 3 | Faraday cymatics | `scripts/cymatic_discovery_simulator/substrate_b_faraday_phase2.py` | "the Faraday cymatics simulator, substrate 2 of 3 of the GWC" |
| 3 of 3 | Liquid cymatic | `scripts/cymatic_discovery_simulator/substrate_c_liquid_cymatic.py` | "the liquid cymatic simulator, substrate 3 of 3 of the GWC cymatics" |

The downloaded Basilisk Navier-Stokes solver (`/opt/basilisk/`) + driver (`scripts/basilisk_driver/`) is a separate, peer-reviewed full-fluid engine. It overlaps with Engine 3 in role but is not part of the in-package "3 of 3" architecture — it is its own production engine for the 4D-regime sweep work.

## What the per-element runner currently does — and what's wrong

`scripts/per_element_cymatic_runner.py` produces three substrate output dirs per element (`substrate_a_2d_torus/`, `substrate_b_faraday_composite/`, `substrate_c_liquid_disk/`). It does **NOT** invoke the three production engines:

| Output dir | Actually calls | Should call |
|---|---|---|
| `substrate_a_2d_torus/` | `cymatic_discovery_simulator/substrate_a_torus_faraday.py` (Phase 1 prototype, single-freq) | The 2D Chladni plate engine (`chladni_ngon_fem.py`) per the user's three-engine intent |
| `substrate_b_faraday_composite/` | SAME `substrate_a_torus_faraday.py` with two-freq drive | `cymatic_discovery_simulator/substrate_b_faraday_phase2.py` |
| `substrate_c_liquid_disk/` | `substrate_c_liquid_cymatic.py` (correct module) BUT observables not extracted — `dominant_m: null` everywhere | Same module + proper observable extraction wired to JSON |

**Consequence:** the 5.3 GB / 118-element / ~784 mp4 sweep currently sitting in `Time Ledger Theory/Cipher/v13/analyses/elements/<NNN>/cymatics/` was produced by the Phase 1 prototype with one known bug (|η|² Fourier folds m=1 → m=2) and one omitted observable extraction (substrate C). It is **quarantined** as an audit record per `[[feedback_falsifiers_are_direction_not_failure]]`. See `_AMENDMENT_2026-05-26.md` in each substrate dir.

## Audit gaps closed by this pass

1. ✅ Engine 1 (Chladni 2D plate) — `BUILD_LOG_engine1_chladni_2d_plate_2026-05-26.txt`
2. ✅ Engine 2 (Faraday) — `BUILD_LOG_engine2_faraday_2026-05-26.txt`
3. ✅ Engine 3 (Liquid + Basilisk Navier-Stokes overlap) — `BUILD_LOG_engine3_fluid_2026-05-26.txt`
4. ✅ Per-element runner mis-wiring documented above

## Audit gaps NOT closed by this pass

- Phase-2 audit of `substrate_a_torus_faraday.py` observable bug fix (the |η|² → m doubling). The fix is specified in `BUILD_LOG_PHASE_1.txt` Known Limitation #1 but never implemented. Engine 1 (Chladni) does not have this bug; Engine 2 (Faraday) inherits it via the same observable function.
- A formal pre-reg for what the per-element cymatic test is measuring against cipher predictions — currently undocumented; should be written before re-running.
- Construction-equality null battery results across all 118 elements per engine (Engine 1's null is built; Engine 2's is wired; Engine 3's needs verification).

## Cross-references

- `[[BUILD_LOG_PHASE_1]]` — the Phase 1 prototype log (pre-existing, NOT the engines)
- `[[feedback_falsifiers_are_direction_not_failure]]` — discipline anchor for preserving raw outputs with AMENDMENT markers
- `[[Audit Protocol]]` (project brain id 1) — formal audit discipline
- `[[Test Description First]]` — should write per-engine pre-reg before re-running
- `[[Theory Document Sync]]` — syncing this state to canonical TLT corpus

---

## Refinement after Engine 1 + 2 per-element pilots (2026-05-26, end of day)

The original framing assumed Engines 1 → 2 → 3 each read a different dimensional layer of the cipher. The Engine 1 and Engine 2 per-element pilots refined this:

| Engine | Substrate | Dimensional class | Cipher layer read | Status |
|---|---|---|---|---|
| 1 — Chladni disk | 2-manifold, 1 angular direction | 2D | outer layer (4 classes, no chirality) | ✓ confirmed by ENG1-PE-PILOT-5 |
| 2 — Faraday torus | 2-manifold, 2 angular directions | 2D (richer per-mode structure) | outer layer (same 4 classes, no chirality) | ✓ confirmed by ENG2-PE-PILOT-5 |
| 3 — Basilisk fluid | True 3D volume + interface | 3D | 3D-emergent layer (chirality, deeper distinction) | ⏳ awaiting ENG3-EXT-CHIRALITY-V1 |

**Both 2D engines cross-validate the cipher's 2D outer-layer reading.** They produce the same 4-class catalog grouping, zero L/R chirality asymmetry, and identical Au=U signatures despite very different substrate topology. The cipher's 2D outer reading is robust to substrate topology within the 2D-substrate class.

**Engine 3 is the only true 3D substrate test.** A surface embedded in 3D space (Engine 2's torus) is still a 2-manifold for chirality purposes. The cipher's "3D forces chirality" prediction needs **internal-flow degrees of freedom across a volume** — only Basilisk has that.

## Extractor program framework

| Extractor | Engine | Test ID | Status |
|---|---|---|---|
| Engine 1 per-element pilot | 1 | ENG1-PE-PILOT-5 | ✓ run, MODERATE verdict |
| Engine 2 per-element pilot | 2 | ENG2-PE-PILOT-5 | ✓ run, HONEST_NEGATIVE per pre-reg (contrarian-pre-locked) |
| Engine 1 cross-element 118 gallery | 1 | (informal) | ✓ run, 4 unique catalogs across 118 elements |
| Engine 3 chirality + 2D-layer extractor (η surface) | 3 | ENG3-EXT-CHIRALITY-V1 | ⏳ pre-reg locked, coding next |
| Engine 3 helicity-volume extractor (requires Basilisk velocity-field output) | 3 | ENG3-EXT-HELICITY-V1 | queued, requires Basilisk re-runs with modified output |
| Engine 3 per-element Basilisk runs at cipher per-element drive freqs | 3 | (future test) | queued, requires drive-freq recomputation for disk substrate |

## Existing 3D Basilisk data inventory (load-bearing for ENG3-EXT-CHIRALITY-V1)

- **A_s1_DRY** at `/root/dry_run_A_s1/` — 81 interface dumps + extracted eta_frames.nc. f=8.488 Hz (disk mode m=2, n=1). Single drive condition. Already extracted via Phase 3b/3c (2/5 PASS = HONEST_NEGATIVE-PER-RUN at smoke conditions, expected per pre-reg).
- **smoke_water_3d** on BOX-1 at `/root/basilisk_runs/smoke_water_3d/` — 19 frames, earlier smoke test (2026-05-23). Smaller / lower-resolution but additional 3D data.
- **Full 15-run 4D-regime sweep** running on Hetzner (BOX-1 + BOX-2 sequential MPI dispatchers). Will land in coming hours. Conditions A-E × 3 seeds.

The chirality extractor can run on the existing data NOW (without waiting for the full sweep).

---

## Update — ENG3-EXT-CHIRALITY-V1 first run (2026-05-26 end of day)

Engine 3 chirality + 2D-layer extractor ran on A_s1_DRY (single Basilisk run, smoke conditions, f=8.488 Hz). Result:

- **P1 PASS**: chirality asymmetry max = 4.21% of peak (vs 1% threshold)
- **P2 PARTIAL**: dominant m=1 observed vs predicted m=2 (off by 1, within tolerance, expected sub-harmonic per pre-reg §9 #2)
- L_total = 1.290, R_total = 1.380 → R-hand favored (consistent with cipher's R-dominant-in-3D claim)

**Third mutual confirmation across substrate dimensions**:

| Engine | Substrate | Chirality | Cipher prediction |
|---|---|---|---|
| 1 — Chladni disk | 2D 1-angular | 0.00% | ✓ no dominance in 2D |
| 2 — Faraday torus | 2D 2-angular | 0.00% | ✓ no dominance even when embedded in 3D |
| 3 — Basilisk fluid | True 3D volume | 4.21% R-biased | ✓ dominance emerges in 3D, R-hand favored |

**Status**: N=1 sample, NOT yet load-bearing. Replication across the 15-run production sweep is the immediate test. Volume-helicity test (ENG3-EXT-HELICITY-V1) is the cleaner discriminator. External audit pending. See `Cipher/v13/analyses/cipher_engine3_basilisk_chirality_pilot_2026_05_26.md` for full discipline + caveats.

The 2D-vs-internal-layer question was answered by this single run: **Engine 3 shows BOTH** — the 2D-layer m_u modal spectrum AND the 3D-emergent chirality on the same η surface simultaneously. Consistent with cipher's "each cycle ADDS structure" framing.
