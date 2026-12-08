# Test Description — Two-Phase Torus Production Runs (geometry-fix controlled comparison)

**Test ID:** TLT-CYM-TORUS-PROD-001
**Date:** 2026-06-19 — PRE-REGISTERED before dispatch, per `[Test Description First]`, `[Outcome Agnostic — Data Shows What It Shows]`, `[Let the Data Speak]`.
**Engine:** `Applications/Cymatics/hetzner_driver/torus_twophase.c` (BASILISK two-phase Faraday in an EMBEDDED TORUS). Validated 2026-06-19 (advances, Faraday energy grows, finite, dumps volume). Status doc: `cipher_basilisk_fluid_layer_status_2026_06_19.md`.
**Supersedes geometry of:** the box-confounded TLT-CYM-DUAL-VOL-001 (`cipher_engine3_dual_regime_volume_dynamics_finding_2026_06_19.md`).

## 1. Motivation — the controlled comparison
The May box sweep's internal vortex arrangement (4D→m=4, 3D→m=8) was confounded by the **square box's 4-fold symmetry** (finding §6.1). This test re-runs at the **same drive frequencies** but with the square box replaced by a **circular-cross-section torus** — so geometry is the ONLY changed variable. If the m=4/m=8 lock came from the box, it should disappear; what remains is the physics. Per the handedness literature review (`handedness_observational_literature_review_2026_06_19.md`), handedness is measured as **emergent**, never imposed (drive is non-chiral Faraday).

## 2. Configuration (LOCKED)
| Param | Value |
|---|---|
| Vessel | embedded torus, major R=0.040 m; minor r per regime |
| Regimes | **4D**: r=0.020 (r/R=0.5, α=45°); **3D**: r=0.02316 (r/R=0.579, α=36°) |
| Fluid | water (ρ=998, μ=1e-3, σ=0.0728) / air (ρ=1.2, μ=1.8e-5) |
| Fill | liquid layer in tube bottom + free surface; gravity −y (azimuthally uniform) |
| Drive | Faraday vertical, amp 5.0 m/s², **single-freq, SAME as box runs** |
| 4D drives | 8.488, 16.077, 17.971 Hz |
| 3D drives | 10.547, 13.773, 16.081 Hz |
| Seeds | 1, 2, 3 (m=3,5,7 IC phases per the 2026-05-27 seed fix) |
| maxlevel | **7 for BOTH regimes** (fixes the prior ml6/ml7 confound) |
| Duration | 2.0 s; output 0.025 s (81 frames); VOL_GRID_N=64 |
| Execution | SERIAL (volume dump is single-process); per-run wall cap 6 h |
| Dispatch | BOX-2 (16c) ← 4D (3 drives × 3 seeds = 9 runs); BOX-1 (8c) ← 3D (9 runs), parallel |

Output: `vol-NNNNN.bin (u.x,u.y,u.z,f)` → `read_volume.py` + vortex/helicity/chirality pipeline.

## 3. Observables (LOCKED)
- **O1 — Box-artifact removed (PRIMARY):** the azimuthal arrangement of vortex cores (`cipher_overlay_volume.py` m_dom) is NO LONGER locked to m=4 (4D) / m=8 (3D). Compare directly to the box runs at the same drives.
- **O2 — Emergent handedness:** net volume helicity sign (∫u·ω) and volume-weighted `sign_omega_y` bias — does the curved torus produce a NET L/R asymmetry (vs the box's seed-flipping sign)? Measured, not imposed.
- **O3 — V_A–V_E** (vorticity, arrangement, helicity, network dynamics, regime contrast) via `analyze_run_volume.py` — now in a box-artifact-free vessel.
- **O4 — Seed variance** genuine (verify post-run, per the prior N=5 collapse lesson).

## 4. Pre-registered expectations (OUTCOME-AGNOSTIC — hypotheses)
1. The m=4 (4D) / m=8 (3D) azimuthal lock is **absent or much weaker** in the torus → confirms it was the box artifact.
2. Some azimuthal organization persists (the cipher's claim) — its m may now be cipher-vocab-relevant ({2,3,4} 4D / {3,5} 3D) rather than box-4-fold.
3. A measurable emergent handedness signal may appear in the curved geometry (or may not — equally informative).

## 5. Falsifiers / honesty
- If m=4/m=8 persists in the torus → the lock was NOT the box (re-open §6.1).
- Free surface inside a curved tube is geometrically nontrivial; if the liquid distribution is pathological, flag it.
- All runs reported incl. failures. Internal contrarian audit → external when API restored.

## 6. Provenance
- Driver `torus_twophase.c` (argv: `<torus_r> <drive_f> <seed>`); dispatch `dispatch_torus_prod.sh`.
- BOX-1 root@5.78.189.153 (3D), BOX-2 root@<BOX2_IP> (4D); output `/root/basilisk_runs/torus_*`.
- Anchors: box finding §6.1; handedness review; BASILISK fluid-layer status doc.
- **Option B (fully-filled single-phase)** = the fidelity upgrade after this (pressure-pin / artificial-compressibility), per the status doc.
