# Test Description — Engine 3 (Basilisk) Chirality + 2D-Layer Extractor

**Test ID:** ENG3-EXT-CHIRALITY-V1
**Date locked:** 2026-05-26 (pre-coding, pre-data extraction)
**Engine:** Engine 3 — Basilisk full Navier-Stokes 3D fluid (peer-reviewed AMR solver, `/opt/basilisk/`, driver at `scripts/basilisk_driver/`)
**Audit doc:** `Time Ledger Theory/Applications/Cymatics/audit/BUILD_LOG_engine3_fluid_2026-05-26.txt`
**Protocol:** `[Test Description First]` (measure twice, cut once) + `[Audit Protocol]`

## 1. Scope

Build a post-hoc extractor that reads Basilisk η-surface output (`out-NNNNN.dat` files → `eta_frames.nc`) and computes:

1. **L(s)/R(s) chiral OAM decomposition** of the η surface
2. **|L|² − |R|² asymmetry** observable — the cipher's "3D forces chirality" prediction test
3. **m_u modal decomposition** of the η surface — for comparison to Engines 1/2 baseline (which showed 4 broad classes, no chirality)
4. **Cipher catalog match** scoring — does Basilisk's η surface show the same 4-class catalog reading as Engines 1/2 (mode-superposition-style), or does the nonlinear 3D fluid overwrite that signal?

This is the **load-bearing test for cipher's 3D-emergent chirality prediction**. Engines 1 (Chladni disk) and 2 (Faraday torus) BOTH showed exactly 0.00 chirality asymmetry — confirming cipher's "no chirality dominance at 2D" prediction. If Engine 3 (true 3D fluid) shows non-zero chirality on the η surface, we have direct mutual confirmation of cipher's 3D-emergent prediction.

## 2. Inputs available

| Data source | Status | Coverage |
|---|---|---|
| `A_s1_DRY` (local, `/root/dry_run_A_s1/`) | ✅ available now | 81 frames at f=8.488 Hz, disk (R=0.04, h=0.02, dim=3). Single drive condition. eta_frames.nc already extracted. |
| `smoke_water_3d` on BOX-1 | ✅ available remotely | 19 frames, earlier smoke (2026-05-23). Different drive conditions. |
| Full 15-run 4D-regime sweep | ⏳ running on Hetzner | 5 drive conditions × 3 seeds. Will land in coming hours. |
| Per-element Basilisk runs | ❌ not yet built | Would require new runs at cipher's torus per-element drive freqs OR recomputation for disk substrate. Future test. |

## 3. Critical limitation — what this extractor canNOT measure

**Basilisk's standard output gives only the η interface, NOT the 3D velocity field.** The cipher's "internal-flow chirality" (the natural fluid-dynamic chirality observable is **helicity** = ∫ u · (∇×u) dV) requires the volume velocity field u(x, y, z, t), which the current `run_faraday.py` does NOT save.

This extractor measures **chirality on the η surface** — which is the 2D projection of the 3D fluid dynamics onto the water-air interface. The cipher framework predicts chirality should emerge in 3D; the surface is the visible 2D shadow of that 3D flow. If the 3D flow IS chiral, the surface should inherit some asymmetry. If the surface is symmetric like Engines 1/2, it means either:
- (a) The 3D flow IS chiral but the projection onto the surface cancels handedness via symmetry
- (b) The 3D flow is NOT chiral (cipher's 3D prediction misses)

A future test (ENG3-EXT-HELICITY-V1, queued) would add velocity-field output to Basilisk runs and compute the volume-integrated helicity directly. That's the cleaner discriminator but requires re-running Basilisk with modified output.

## 4. Pre-registered predictions (LOCKED — pre-extraction)

### P1 (load-bearing) — Chirality emerges on Basilisk η surface
**PASS** if max |L|² − |R|² on η surface > 1% of peak intensity for at least one of the available 3D Basilisk runs. **FAIL** if surface chirality is < 1% (effectively zero like Engines 1/2).

Pre-locked interpretation:
- **PASS** → cipher's 3D-emergent prediction confirmed; 3D fluid dynamics break L/R symmetry, even when projected onto the surface
- **FAIL** → either (a) surface projection cancels 3D chirality (need helicity-direct test to discriminate), or (b) cipher's 3D prediction is too aggressive and chirality requires additional structure (specific drive, broken-symmetry boundary, etc.)

### P2 (load-bearing) — Surface m_u decomposition matches 2D-layer baseline
On A_s1_DRY (drive at 8.488 Hz = disk mode (m=2, n=1) per the eigenfrequency calculator), the cipher's outer-layer 2D reading would predict dominant m=2 on the η surface — the same prediction as a Chladni or torus surface driven at this mode.

**PASS** if dominant m on Basilisk η = 2 (matches the cipher-disk-mode prediction).
**PARTIAL** if dominant m ∈ {1, 2, 3} (Mathieu cascade near the predicted mode).
**FAIL** if dominant m is far from 2 (chaotic / nonlinear mode-mixing dominated; surface no longer reads as a single eigenmode).

### P3 (informative) — Is the 4-class catalog signature recoverable when multi-mode driving is applied?
Cannot be tested on A_s1_DRY (single-frequency). Requires full 15-run sweep with two-freq (Edwards-Fauve 3:2) conditions or a future broadband-drive test.

For Conditions C and D in the production sweep (two_freq 3:2 composite), check whether the surface shows the cipher's catalog-superposition pattern. PASS if the modal content matches the cipher's m_u catalog for these drives.

### P4 (informative) — Au=U degeneracy break check (requires per-element runs)
Cannot be tested on existing data. Queued for per-element Basilisk run pass (would need separate test design).

### Cluster verdict gates

- **STRONG VALIDATION**: P1 + P2 PASS — Basilisk 3D fluid breaks chirality AND reproduces cipher's 2D-layer m_u baseline. Triple-engine confirmation (Engines 1, 2 confirm 2D outer layer; Engine 3 confirms 3D-emergent chirality plus carries the 2D reading through).
- **MODERATE**: P1 OR P2 PASS — partial 3D confirmation; either chirality emerges (P1) without clean 2D-layer carry-through (P2), or 2D layer carries through (P2) without 3D chirality emerging on the surface (P1 FAIL pointing to surface-projection-cancellation).
- **HONEST_NEGATIVE**: neither P1 nor P2 PASS — Basilisk's 3D dynamics neither break chirality on the surface nor cleanly read the cipher's m_u catalog. The 2D-layer reading robust on Engines 1/2 may not extend to nonlinear 3D dynamics; the 3D-emergent chirality prediction may need direct helicity-volume measurement, not surface projection.
- **PIPELINE FAIL**: extractor errors or data missing.

## 5. Outputs

Per Basilisk run analyzed:
- `<run_dir>/chirality_extraction.json` — m_u decomposition, |L|² − |R|² asymmetry, dominant-m, P1/P2 verdicts
- `<run_dir>/chirality_panels.png` — L intensity, L phase, R intensity, R phase, |η|², asymmetry (matching Engine 1/2 6-panel format for direct comparison)
- `<run_dir>/spectral_decomposition.png` — m_u Fourier power spectrum of the time-averaged η field

Aggregate across all runs analyzed:
- `engine3_chirality_extractor_results_2026-05-26/aggregate_summary.json`
- `engine3_chirality_extractor_results_2026-05-26/cross_run_comparison.png` — chirality + dominant-m by drive condition
- `engine3_chirality_extractor_results_2026-05-26/verdict_report.md`

## 6. Engine 3 extractor design

Pseudocode:

```
def extract_chirality(eta_frames_nc, drive_condition):
    ds = open eta_frames_nc
    eta_field = ds.eta_field  # shape (time, r_grid, theta_grid) for polar regrid
    r_grid, theta_grid = ds.r, ds.theta

    # Take time-averaged η on the polar grid (analogous to Engines 1/2 standing-wave view)
    # OR take a representative late-time snapshot when patterns have established
    eta_avg = mean(eta_field[t_late:], axis=0)

    # 2D Fourier decomposition along theta at each radius
    # Cipher's m_u is the azimuthal mode index — directly comparable to Engines 1/2
    F_complex = fft(eta_avg, axis=theta_axis)  # complex Fourier coefficients per (r, m)

    # Form L/R chiral OAM components from complex Fourier coefficients
    # F[+m] = (cos + i sin) component → L (CCW)
    # F[-m] = (cos - i sin) component → R (CW)
    L_per_m = |F[+m]|² for m = 1..M
    R_per_m = |F[-m]|² for m = 1..M

    # Spatial total intensity per chirality (integrate over r)
    I_L = sum_r r * sum_m L_per_m(r) dr     # 2D area-weighted
    I_R = sum_r r * sum_m R_per_m(r) dr
    asymmetry = (I_L - I_R) / (I_L + I_R + epsilon)

    # Dominant m (matches Engines 1/2 dominant-m readout)
    spectrum_m = sum_r r * (L_per_m(r) + R_per_m(r)) dr
    m_dominant = argmax(spectrum_m[1:]) + 1   # exclude m=0

    # P1 verdict: asymmetry > 1% threshold
    # P2 verdict: m_dominant ∈ {1, 2, 3} for A_s1_DRY (drove at mode m=2)

    return {
        "asymmetry_normalized": asymmetry,
        "asymmetry_max_abs_per_m": [|L_per_m - R_per_m| / max(L_per_m + R_per_m, 1e-12) for m],
        "dominant_m": m_dominant,
        "spectrum_m": spectrum_m,
        "predicted_dominant_m_from_drive": predicted from drive_condition,
        "P1_pass": asymmetry > 0.01,
        "P2_pass": m_dominant in expected_set_from_drive,
    }
```

Same 2D Fourier infrastructure as Engines 1/2 — direct comparability of observables.

## 7. Critical interpretation note

If Basilisk η-surface chirality = 0 like Engines 1/2:
- This does NOT immediately falsify cipher's 3D-emergent prediction
- The cipher predicts chirality emerges in 3D **volume**, and a 2D surface is a projection that CAN cancel handedness via mirror symmetry of the surface even when the bulk flow is chiral
- The DIRECT discriminator is the helicity-volume test (ENG3-EXT-HELICITY-V1, requires Basilisk velocity-field output, queued)
- A NEGATIVE on surface chirality + a POSITIVE on volume helicity would confirm cipher's prediction with surface-projection caveat

## 8. Discipline anchors

- Pre-reg locked 2026-05-26 BEFORE extractor code is written
- Engine 3 audit reference: `BUILD_LOG_engine3_fluid_2026-05-26.txt`
- Three-engine architecture: `THREE_ENGINE_ARCHITECTURE_2026-05-26.md` — Engine 3 = true 3D substrate
- Engine 1 baseline: `cipher_2D_outer_layer_chladni_match_2026_05_26.md`
- Engine 2 baseline: `cipher_engine2_torus_pilot_2026_05_26.md`
- Cipher framework basis: `internal_spiral_geometry.txt`

## 9. Honest contrarian framing

The most likely HONEST_NEGATIVE failure modes (pre-locked):

1. **Surface chirality = 0 even on 3D Basilisk** — the η surface is a 2D scalar field; mirror symmetry of the disk geometry cancels any handedness in the time-averaged surface response, even if the bulk velocity is chiral. This means surface-η chirality is the wrong observable to test cipher's 3D prediction; helicity-volume is the load-bearing test (needs Basilisk re-run with velocity output).

2. **Dominant m on Basilisk η ≠ predicted 2** — the nonlinear Mathieu / Faraday dynamics may produce sub-/super-harmonic mode cascades that shift the dominant response away from the simple eigenmode prediction. PASS at PARTIAL (m ∈ {1, 2, 3}) but not STRONG.

3. **Cipher catalog m_u signature not visible on Basilisk η** — multi-mode superposition under nonlinear coupling may produce a chaotic surface that doesn't read as a single cipher catalog signature. This would mean the cipher's clean 2D-layer reading doesn't extend to nonlinear 3D dynamics — meaningful finding either way.
