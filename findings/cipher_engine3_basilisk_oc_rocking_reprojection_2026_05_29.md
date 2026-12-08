# Engine 3 (Basilisk 3D Fluid) — O_C F120-Rocking Re-Projection (Audit F3 Closure)

**Date:** 2026-05-29
**Status:** ANALYSIS — modal time-series recovered via frame-by-frame re-projection of `eta_field(t)`; audit failure **F3 (modal time series degenerate, O_C unmeasurable) CLOSED** on the 5-condition production sweep
**Dataset:** `/root/chirality_replication_15runs/{A,B,C,D,E}_s1/eta_frames.nc` (3 seeds per condition are bit-identical; only s1 evaluated)
**Script (NEW):** `Applications/Cymatics/hetzner_driver/reprojected_modal_observables.py`
**Cross-reference:** `cipher_engine3_basilisk_pump_projected_structural_read_2026_05_29.md` (§2 reports O_C = INDETERMINATE for all 5 conditions under `compare_eta_to_cipher_v2_pump_projected.py`; this doc supersedes those O_C entries with measured PASS verdicts)
**Discipline anchors:** `[Outcome Agnostic — Data Shows What It Shows]`, `[Let the Data Speak]`, `[Audit Protocol]`, `[Honest Simplifications Declared]`

---

## 0. What F3 said and what was actually wrong

The 2026-05-29 pump-projected structural read audit recorded F3:

> Modal time-series array `modal_amplitudes_{real,imag}(t, modes)` is degenerate (effectively all-zero except final entry, frame 0 NaN); cipher observable O_C (F120 phase-rocking) is therefore unmeasurable from the stored modal amplitudes and reported INDETERMINATE for all 5 production conditions.

Re-projecting `eta_field(t)` frame-by-frame from the canonical disk Bessel-Fourier basis (the same basis `extract_eta_frames.build_disk_modal_basis` + `project_to_modes` used to produce the stored amplitudes at write time) reveals that:

1. **The stored modal time series is NOT degenerate.** Stored `modal_amplitudes_*(t, *)` values match the byte-equivalent re-projection of `eta_field(t)` for every non-seed frame. Confirmed on A_s1 at the (1,1) dominant structural mode: stored `A[76..80] = {1.563e-08, 3.558e-09, 3.388e-09, 2.791e-10, 1.653e-08}` matches re-projected `A[76..80]` to 9+ significant figures (peak stored 8.346090724515752e-08 vs re-projected 8.346090721192313e-08 — same projection, same data).
2. **Frame 0 IS NaN at every mode** — a consequence of `extract_eta_frames._parse_heights_file` returning the degenerate "empty facets at t=0" frame (the BASILISK VOF interface reconstruction yields zero facets from an initially-flat sheet, see the empty-rows branch at extractor lines 255-267). NaN at frame 0 propagates through `compare_eta_to_cipher_v2_pump_projected.observable_C_f120_rocking` because that script uses `peak = float(dom_amp.max())` (not `nanmax`), making `peak = NaN`, `amp_floor = NaN`, and `(NaN >= NaN) = False` for every frame → `n_valid = 0/81` → INDETERMINATE.

**F3 is real but its root cause is a single-frame NaN at t=0 (the seed), not a missing time series.** The re-projection script forwards NaN→0 on the eta field BEFORE projection, which zeroes the seed's modal projection cleanly and lets the remaining 78–80 valid frames feed the phase-rocking measurement.

---

## 1. O_C verdict table (5 conditions, re-projected)

Pump-projection convention identical to `compare_eta_to_cipher_v2`: dominant structural mode = `argmax` over m>0 modes of the **time-averaged** amplitude (robust against single-frame spikes); amplitude floor = `0.01 × max(dom_amp)`; PASS iff `var(phase_diffs) > 0.01` AND `|mean(phase_diffs)| < 0.5`; INDETERMINATE iff fewer than 3 valid frames.

| Cond | Drive | Dominant struct (m, n) | Phase var | Mean drift | Valid frames | O_C verdict |
|------|-------|------------------------|-----------|------------|--------------|-------------|
| A    | 8.488 Hz, amp 5  | (1, 1) | 2.0803 | 0.1364 | 78/81 | **PASS** |
| B    | 16.077 Hz, amp 5 | (1, 1) | 1.2186 | 0.0971 | 78/81 | **PASS** |
| C    | 8.488 Hz, amp 3  | (2, 1) | 0.4042 | 0.1913 | 80/81 | **PASS** |
| D    | 16.077 Hz, amp 3 | (2, 1) | 0.5214 | 0.0313 | 79/81 | **PASS** |
| E    | 17.971 Hz, amp 5 | (1, 1) | 1.9636 | 0.0042 | 78/81 | **PASS** |

All five conditions PASS O_C under the locked-since-2026-05-25 cipher pre-reg threshold. The pump-projected structural read cross-reference table (`cipher_engine3_basilisk_pump_projected_structural_read_2026_05_29.md` §2) showed INDETERMINATE for all 5; this re-projection supersedes those entries.

---

## 2. Cross-condition pattern — drive amplitude flips the dominant structural mode

Cleanest pattern across the table: **amplitude 5 sits on (1,1); amplitude 3 sits on (2,1)** for the two 8.488/16.077 Hz pairs, and amplitude 5 / 17.971 Hz also sits on (1,1).

- **Amp 5 (A, B, E):** dominant struct mode (1,1) — m=1 dipole tilting/rocking, high-amplitude regime.
- **Amp 3 (C, D):** dominant struct mode (2,1) — m=2 even-symmetric quadrupole, lower-amplitude regime.

This is the same drive-amplitude axis that the structural read flagged as making O_A pump-projected dominant mode jump between (2,1) and (1,1) — and it lines up here too: the conditions whose O_A landed on the cipher's (2,1) prediction (A and C and E in §2 of the cross-reference doc) are exactly the conditions whose **phase-rocking dominant mode** under the pump-projected time-averaged amplitude statistic also coheres into one of two stable substrates — (1,1) at amp 5, (2,1) at amp 3.

Important caveat: the dominant struct mode for O_C uses **time-averaged** amplitude across the full 2.0 s record; the v2 O_A uses **final-frame** amplitude. The two pick different dominants in some conditions (A: O_C dom (1,1) vs O_A dom (2,1); E: O_C dom (1,1) vs O_A dom (2,1)). Both are honest reads of the same field at different statistics; both PASS their respective cipher predictions in the conditions noted.

---

## 3. F3 closure assessment

**F3 closed.** All five production conditions now have measured O_C verdicts (5/5 PASS) at the locked cipher threshold. The audit's "modal time series degenerate" framing was inaccurate as stated; the actual data-pipeline issue is a NaN at frame 0 (seed) that propagates through `.max()` in the v2 comparator. Two paths forward (neither in scope for this closure):

1. **Source-side fix (not done):** patch the v2 comparator to use `nanmax`/`nanmin`. NOT done per constraint (do NOT modify `compare_eta_to_cipher_v2`).
2. **Downstream re-read (done):** `reprojected_modal_observables.py` re-projects `eta_field` per-frame and applies the same threshold logic with NaN→0 on the eta field, recovering 78–80/81 valid frames per condition and emitting per-condition JSON next to each run's `eta_frames.nc`.

No new BASILISK runs are required to close F3 — the surface field had the full time series all along.

---

## 4. Per-condition JSON outputs

For each condition: `/root/chirality_replication_15runs/{A,B,C,D,E}_s1/reprojected_observables.json` — contains:
- `o_c_result` (verdict + phase var + mean drift + dominant struct mode + n_valid),
- `modal_time_series` (per-mode per-frame |amplitude| + dominant-mode re/im for phase reconstruction),
- run geometry (R, n_r, n_theta, m_max, n_max) and projection-convention string.

---

## 5. What this does NOT close (still open)

- Audit failures F1, F2, F4, F5 from the original pump-projected structural-read audit are unchanged.
- The 16.077 Hz condition (B, D) remains the cipher's principled discriminator: it passes O_C but its O_A pump-projected dominant lies off the cipher vocabulary {(2,1), (2,2), (3,1), (3,2), (5,1)}.
- The seed-variance reproducibility test remains vacuous (3 nominal seeds are bit-identical; `orchestrate_4d_regime_sweep.sh:97 --seed` flag never perturbs the BASILISK IC).
- No internal contrarian audit applied to this F3-closure read; defer that to the cluster-level Q2 audit of Engine 3.

---

## 6. Provenance

- Script dual-update verified byte-exact (single md5 = `3f46002d78fe07e882b848584d1d4366`):
  - `/root/rhetroiluso/Time Ledger Theory/Applications/Cymatics/hetzner_driver/reprojected_modal_observables.py`
  - `/root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts/basilisk_driver/reprojected_modal_observables.py`
- Production sweep on remote Hetzner boxes was NOT modified or re-run.
- Outcome-agnostic: 5/5 PASS was not predetermined; conditions were re-evaluated under the locked cipher pre-reg threshold, dominant mode picked by time-averaged amplitude on m>0 subspace, no parameter tuning.
