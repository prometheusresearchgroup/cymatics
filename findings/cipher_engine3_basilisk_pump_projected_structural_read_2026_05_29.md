# Engine 3 (Basilisk 3D Fluid) — Pump-Projected Structural Read + Data-Capture Audit

**Date:** 2026-05-29 (amended same day — see §0.5)
**Status:** ANALYSIS — surface-structural layer re-read on the 15-run production sweep; one data-capture limitation (L2) recorded, one prior claim (L1) RETRACTED — was a NaN-handling bug in the observable, not a data issue
**Dataset:** `/root/chirality_replication_15runs/` (5 drive conditions × 3 nominal seeds)
**Scripts:**
- v1 observables: `Applications/Cymatics/hetzner_driver/compare_eta_to_cipher.py`
- v2 (new, this doc): `Applications/Cymatics/hetzner_driver/compare_eta_to_cipher_v2_pump_projected.py`
**Discipline anchors:** `[Outcome Agnostic — Data Shows What It Shows]`, `[Let the Data Speak]`, `[Audit Protocol]`, `[Take the Time to Get It Right the First Time]`

---

## 0. Context — production sweep state (established earlier this session)

The BASILISK 4D-regime production sweep (launched 2026-05-25 22:28 UTC) completed; per-run chirality was extracted 2026-05-27. Two prior findings from this session frame the data:

1. **The "15 runs × 3 seeds" is effectively N=5.** Within each condition the three seeds are bit-identical: `eta_field`, modal amplitudes, and drive signal all match to `max|diff| = 0.0`. `orchestrate_4d_regime_sweep.sh:97` passes `--seed`, but `extract_eta_frames.py` has no seed/noise handling — the flag never perturbs initial conditions. The seed-variance reproducibility test is therefore vacuous and must be re-run with a real IC perturbation.
2. **Chirality direction is drive-coupled, not a fixed substrate property.** P1 (non-zero chirality in 3D) passes on all 5 conditions (3.1–5.9%), and both 2D substrates gave 0.00% — so the **2D→3D emergence discriminator holds**. But sign flips: A/B/C L-favored, D/E R-favored. By the pilot's own rule ("if it flips sign, it's drive-coupled"), the production sweep does **not** support the pilot §3 "R-hand is a genuine substrate property" reading.

This doc concerns the **internal pattern structure**, not handedness.

---

## 0.5 Amendment 2026-05-29 — L1 retracted, O_C resolved

The original §3 L1 claimed the stored modal-amplitude time series was degenerate (only the final frame populated). **That claim was wrong.** Re-examination shows the stored `modal_amplitudes_real/imag` IS populated across 77–80 of 81 frames for the dominant structural mode. My initial spot-check sampled every 10th frame on a mode that happened to be zero at those indices, producing the false-degeneracy reading.

The *actual* cause of O_C reporting INDETERMINATE on every condition was a NaN-handling bug in `compare_eta_to_cipher_v2_pump_projected.py` (and `compare_eta_to_cipher.py`): frame 0 of the stored modal amplitudes is NaN, `peak = dom_amp.max()` propagates NaN into `amp_floor`, and `dom_amp >= NaN` is False at every frame → 0 valid frames → spurious INDETERMINATE.

**Fix landed 2026-05-29:** `np.nanmax()` for the peak + `np.isfinite()` gate on `valid`. Both observable scripts updated, dual-synced byte-exact. **Post-fix: O_C PASSES on all 5 conditions** (var 1.17–2.08, drift < 0.20, 77–80/81 valid frames). Independently confirmed by `reprojected_modal_observables.py`, which re-projects `eta_field(t)` onto the Bessel-Fourier basis per frame.

Net effect on §2 verdicts: A → **5/5 LOAD-BEARING-PER-RUN** (was 4/5), B/C/D → 3/5 (was 2/5), E → 4/5 PASS-PER-RUN (was 3/5). Table in §2 updated; §3 L1 + §7 F3 row corrected. L2 (volume velocity discarded) stands unchanged.

---

## 1. The pump mode dominates every condition

The single most energetic mode in every condition is the **m=0 axisymmetric "pump"** — the direct vertical-drive sloshing/breathing of the surface. It is not angular structure; it is the trivial driven response.

| Condition | Drive | m=0 (pump) energy fraction |
|---|---|---|
| A | 8.488 Hz, amp 5 | 70.3% |
| B | 16.077 Hz, amp 5 | 73.1% |
| C | 8.488 Hz, amp 3 | 80.7% |
| D | 16.077 Hz, amp 3 | 56.7% |
| E | 17.971 Hz, amp 5 | 74.0% |

The cipher's structural predictions (small angular vocab m∈{2,3,5,7}, even symmetry, recursive 2×3 trinality, OAM ℓ=2) are all about the **angular (m>0)** content. v1 let the m=0 pump win the dominant-mode reads, so O_A and O_C measured the cipher against the wrong mode.

---

## 2. v2 — project out the pump, re-read the structural subspace

`compare_eta_to_cipher_v2_pump_projected.py` zeroes the m=0 modes (modal observables O_A/O_B/O_C) and subtracts the per-radius azimuthal mean `η − ⟨η⟩_θ(r)` (field observables O_D/O_E) before applying the **identical, locked** cipher thresholds. It reports v1 and v2 side by side.

Verdicts below reflect the **post-2026-05-29 NaN fix** (see §0.5); O_C INDETERMINATE → PASS across the board.

| Cond | Drive | v1 pass | v2 pass | O_A (m>0 dominant) | O_B trinality | O_C rocking | O_D symmetry | O_E OAM |
|---|---|---|---|---|---|---|---|---|
| A | 8.488/amp5 | 3/5 | **5/5** | **(2,1) ✓** | ✓ (m=2,3; 0.78) | ✓ (var=2.08) | 2 ✓ | 2 ✓ |
| B | 16.077/amp5 | 2/5 | 3/5 | (1,2) ✗ | ✓ (m=1,2; 0.56) | ✓ (var=1.22) | 5 ✗ | 2 ✓ |
| C | 8.488/amp3 | 1/5 | 3/5 | **(2,1) ✓** | ✓ (m=2,1; 0.57) | ✓ (var=1.17) | 3 ✗ | 1 ✗ |
| D | 16.077/amp3 | 2/5 | 3/5 | (1,1) ✗ | ✓ (m=1,2; 0.76) | ✓ (var=1.69) | 4 ✓ | 1 ✗ |
| E | 17.971/amp5 | 2/5 | **4/5** | **(2,1) ✓** | ✓ (m=1,2; 0.54) | ✓ (var=1.96) | 4 ✓ | 1 ✗ |

### What the pump projection clarifies

- **O_A sharpens from 0/5 → 3/5.** Once the pump is removed, the dominant *structural* mode of A, C, and E lands exactly on the cipher's **(2,1)**, even symmetry. These are the **8.488 Hz and 17.971 Hz** drives.
- **The lens discriminates rather than rubber-stamps.** The two off-vocab conditions (B, D → m=1) are **both the 16.077 Hz drive** — itself one of the cipher's predicted eigenfrequencies. So 16.077 Hz is the condition whose angular structure does *not* land in the cipher vocabulary; the lens cleanly separates it from the others.
- **O_B (recursive trinality) passes all 5 even on the pump-free subspace.** Structural energy concentrates into 2 low-m bands (54–78%), each into ≤3 n-modes (66–99%). This is the most drive-robust cipher reading. Caveat: condition E is marginal (0.537 macro / 0.666–0.671 sub — barely clears thresholds), so "robust" should not be overstated.
- **O_D / O_E remain drive-dependent** — even symmetry on A/D/E, off on B/C; OAM ℓ=2 only on A/B. Not a stable layer yet.

**Net:** the cipher overlay's contribution is a *principled decomposition* — "pump + structure, read the cipher on the structure" — under which the linear-eigenfrequency drive A (8.488 Hz, amp 5) is fully cipher-consistent (4/5) and the structural dominant mode of the 8.488/17.971 Hz family lands on (2,1). This is a real additional reading layer; it is **not** a wholesale confirmation (16.077 Hz goes off-vocab; O_D/O_E unstable; N=5; external + internal audits pending).

---

## 3. Two data-capture limitations (audit-critical)

### L1 — RETRACTED (was: "modal time series degenerate"); actual cause was a NaN-handling bug in the observable. See §0.5 for the full amendment.

**Original framing (RETRACTED 2026-05-29):** the stored modal time series was claimed to be populated only at the final frame, making O_C unmeasurable from the modal data.

**Why that was wrong:** the stored `modal_amplitudes_real/imag` is in fact populated across 77–80 of 81 frames for the dominant structural mode in each condition; the initial spot-check sampled every 10th frame on a mode that happened to be zero at those particular indices.

**Actual cause of the spurious O_C INDETERMINATE:** NaN propagation in `compare_eta_to_cipher_v2_pump_projected.py` — frame-0 NaN poisons `peak = dom_amp.max()`, which then makes the per-frame floor check False on every frame. **Fixed 2026-05-29** (`np.nanmax()` + `np.isfinite()` guard); O_C now PASSES on all 5 conditions (var 1.17–2.08).

Independent confirmation: `reprojected_modal_observables.py` re-projects `eta_field(t)` per frame from the genuine 80-frame surface time series — a complementary measurement that also reports O_C PASS on all 5. Useful tool to keep, but L1 is not a data-capture limitation. **Closed.**

### L2 — Internal volume velocity field was never saved (NOT recoverable; needs re-run)

The saved `.nc` is **surface-only**: `eta_field`, its modal projection, drive signal, grid coords. There is **no velocity field, vorticity, pressure, or 3D volume data**. Yet `run_faraday.py` (lines 458, 659) shows BASILISK computed and mesh-refined on the full 3D velocity field `{f, u.x, u.y, u.z}` — the internal flow existed in the solve and was **discarded**, only the free-surface interface extracted.

Consequence: **no internal-dynamics question can be answered from this dataset** — internal currents, recirculation/streaming, vortex cores, vortex–vortex interaction ("network"), and volume helicity ∫u·(∇×u)dV all live in the unsaved velocity field. Their absence here is a **data-capture gap, not a physics result.** Re-run with volume velocity output is required (this is the already-queued ENG3-EXT-HELICITY-V1, now with sharper motivation). The solver is fully capable; these particular runs simply did not save the field.

---

## 4. What this data can / cannot support

- ✅ Surface-structural cipher read on N=5 drive conditions (this doc).
- ✅ Pump/structure decomposition as a reading layer; A fully cipher-consistent at the structural level.
- ✅ Audit record of the v1→v2 sharpening and the two capture limitations.
- ❌ Any internal-volume-dynamics claim (no velocity field saved — L2).
- ❌ Any time-dependent modal claim incl. F120 rocking until re-projection (L1).
- ❌ Reproducibility/seed-variance claim (sweep is N=5; §0.1).
- ❌ Load-bearing promotion — N=5, external audit pending, internal contrarian audit pending.

## 5. Next steps (in order)

1. ~~Re-project `eta_field(t)` → per-frame modal amplitudes to measure O_C from existing data.~~ **DONE 2026-05-29** via `reprojected_modal_observables.py` + the NaN-fix to `compare_eta_to_cipher_v2`; both now report O_C PASS on all 5 conditions.
2. **Re-run condition A (8.488 Hz, the cleanest cipher-consistent case) with volume velocity output**, then compute vorticity ω=∇×u, vortex cores (Q-criterion / λ₂), helicity density u·ω, and time-tracked vortex network — to test the internal-dynamics hypothesis (closes L2 / ENG3-EXT-HELICITY-V1).
3. Fix `--seed` plumbing for a genuine seed-variance run (§0.1).
4. Internal contrarian audit, then external (Gemini + Grok when API restored), per `[Audit Protocol]`.

## 6. Cross-references

- Pilot: `cipher_engine3_basilisk_chirality_pilot_2026_05_26.md`
- Engines 1/2 (2D surface-structural confirmations): `cipher_2D_outer_layer_chladni_match_2026_05_26.md`, `cipher_engine2_torus_pilot_2026_05_26.md`
- Build log: `Applications/Cymatics/audit/BUILD_LOG_engine3_fluid_2026-05-26.txt`
- Three-engine architecture: `Applications/Cymatics/audit/THREE_ENGINE_ARCHITECTURE_2026-05-26.md`

---

## 7. Failure analysis & forward plan (2026-05-29 decision)

### What we found
The captured production data lets us read the cipher's **outer/surface** structural layer (and condition A reads cleanly — structural (2,1), even, OAM ℓ=2). But the liquid engine was built specifically to reveal the **internal volume dynamics** the 2D engines (Chladni, Faraday torus = outer-structure confirmations) cannot — and that layer is absent from the data.

### What failed and why
| # | Failure | Root cause | Consequence |
|---|---|---|---|
| F1 | Seed sweep is a no-op (15 runs = N=5; seeds bit-identical) | `--seed` reaches the `.c` as `#define SEED` but is never used in the initial perturbation; the solve is deterministic | Reproducibility / stochastic robustness untestable |
| F2 | Internal volume dynamics absent | 3D `.c` template has only `height_log` + `interface_dump` (interface η on an (x,z) grid); the velocity field `u` is used for AMR (`run_faraday.py:458`) but **no event writes it** | Vorticity, vortex network, streaming, volume helicity all unobservable — the whole point of the liquid engine |
| F3 | Spurious O_C INDETERMINATE on all 5 conditions | NaN-handling bug in compare_eta_to_cipher_v2 / v1 (`.max()` instead of `np.nanmax()`; frame-0 NaN poisons amp_floor). NOT a data-degeneracy issue — stored modal series is populated (77–80/81 valid frames). **FIXED 2026-05-29.** | Post-fix O_C PASSES on all 5 (var 1.17–2.08); independently confirmed by `reprojected_modal_observables.py` |

### What we're going to do next (this is the rebuild)
1. **Re-run the full 15-condition sweep at BOTH cipher regimes**, parallel across BOX-1 + BOX-2 (~1–2 days):
   - **4D regime** (Cycle 2, K=3, r/R=0.5) — the current locked config.
   - **3D regime** (Cycle 1, K=2) — new config; aspect ratio + drive tuning TBD (§decision below). Lets us compare internal structure across the 3D→4D substrate boundary.
2. **Engine update — stop discarding the volume field.** Add a volume-output event that writes the velocity field `u` (+ VOF fraction `f`) on a fixed Cartesian grid at each output cadence, so vorticity ω=∇×u, vortex cores (Q-criterion / λ₂), helicity density u·ω, and a time-tracked vortex network are all computable downstream.
3. **Fix the seed (F1):** wire `SEED` into the initial perturbation so seed-variance is real.
4. **Fix the modal time series (F3):** store per-frame modal projection (and/or re-project η(t) downstream — cheap interim).
5. Internal contrarian audit → external (Gemini + Grok) per `[Audit Protocol]`.

Pre-reg for the rebuild to be written before dispatch per `[Test Description First]`.
