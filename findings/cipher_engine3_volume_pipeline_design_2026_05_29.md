# Engine 3 (BASILISK 3D Fluid) -- Volume-Dynamics Analysis Pipeline (Design + Smoke Validation)

**Date:** 2026-05-29
**Status:** FIRST-CUT BUILD + smoke-validated; production-grade iteration deferred until the dual-regime sweep lands
**Pre-reg lineage:** `Applications/Cymatics/audit/test_basilisk_dual_regime_volume_capture_2026_05_29.md`
**Companion audit:** `cipher_engine3_basilisk_pump_projected_structural_read_2026_05_29.md` (L2: internal-volume gap that motivated this build)
**Discipline anchors:** `[Test Description First]`, `[Outcome Agnostic]`, `[Take the Time to Get It Right the First Time]`, `[Audit Protocol]`

---

## 1. Why this exists

The prior 4D-regime sweep saved only the free-surface eta -- the same OUTER layer Engines 1 and 2 already confirmed. The dual-regime sweep launched 2026-05-29 (commit 864d0c52 of `run_faraday.py`) finally writes the **internal velocity field** as `vol-NNNNN.bin` on a 128^3 Cartesian grid each frame. The whole point of the liquid engine is to read the cipher on the bulk -- the structured time-evolving vortex network -- not just the boundary. This pipeline is the readout machinery.

The pipeline is built BEFORE production data lands so that the moment the first complete run finishes we can ingest immediately, and so that the readout logic is implementable and auditable on a smoke fixture without being tuned to any production results.

## 2. Volume data format (the input contract)

Authoritative source: `run_faraday.py` `_C_TEMPLATE_3D` `event volume_dump` (around lines 670-723).

* **`vol-NNNNN.bin`** -- raw float64 binary, shape `(N, N, N, 4)` in C order; loop order `ix(outer) -> iy(mid) -> iz(inner)`. Four fields per cell in the order `(ux, uy, uz, f)`. `f` is the VOF liquid indicator in [0, 1]; `f > 0.5` defines the liquid mask.
* **`vol_meta.txt`** -- text key-value: `grid_n`, `x_min/max`, `y_min/max`, `z_min/max`, `loop_order`, `fields`, `dtype`. y is gravity-aligned; the liquid box is `y in [-h, 0]`.
* **`vol_times.dat`** -- tab-separated `frame_idx \t t_seconds`, one per frame.
* **Cell-center coords:** `x_i = x_min + (x_max - x_min) * (i + 0.5) / N` (matches engine's `xs = -R + 2R*(i+0.5)/N`); same for y, z.
* **Production size:** 128^3 * 4 * 8 = 67,108,864 bytes (67 MB) per frame; ~5.4 GB per run at 80 frames. Smoke = 32^3 * 5 frames ~= 5.2 MB total.

## 3. Module map

All under `Applications/Cymatics/hetzner_driver/` and mirrored under `prometheus_research_group/geometric_wave_compute/scripts/basilisk_driver/` byte-exact (md5 verified).

| # | Module | Role | First-cut vs Production |
|---|---|---|---|
| 1 | `read_volume.py` | I/O. Parses `vol_meta.txt`, discovers `vol-*.bin`, reads `vol_times.dat`, returns `VolumeRun(data=(T,N,N,N,4), grid={x,y,z,dx,dy,dz,times,...})`. CLI prints shape sanity. | Production-ready. Eager-loads the full series; lazy/streaming added later only if memory becomes an issue (~5 GB for one 128^3 run is fine on the analysis box). |
| 2 | `volume_derived_fields.py` | Per-frame omega = curl(u), Q-criterion, lambda_2 (Jeong & Hussain 1995), helicity density h = u . omega, integrated H over the liquid mask. Velocity gradient via `np.gradient` with physical spacings. lambda_2 evaluated only where Q > 0 for speed (the only place it carries vortex-identification signal). | Math is production-ready (passes analytic rigid-rotation check: omega_y exact, Q = 0.25 = Omega^2, lambda_2 = -0.25). The Q>0 gating for lambda_2 is the only first-cut shortcut -- swap to whole-field eigenvalues if a follow-up needs the negative ridge outside Q>0. |
| 3 | `vortex_cores.py` | scipy.ndimage 6-connectivity labeling of (Q > Q_threshold) restricted to liquid. Per-core: centroid xyz + cylindrical (r, theta), cell count + physical volume, max Q, mean vorticity vector, sign(omega_y). | First-cut. Threshold defaults to 5% of per-frame Q max (auto-adaptive, amplitude-agnostic across regimes) with optional absolute floor. 6-connectivity is the conservative choice; 26-connectivity is one line to swap if cores fragment too aggressively. min_cells=4 to suppress single-pixel speckle. |
| 4 | `vortex_tracking.py` | Greedy nearest-neighbor centroid matching between consecutive frames, gated by sign(omega_y) compatibility. Distance cutoff = 0.25 R by default. Detects 1->1 propagation, 1->N split, M->1 merge, births (unmatched in t+1), deaths (unmatched in t with all desired neighbors taken). | First-cut. Greedy is sufficient for the tens-of-cores regime expected from production. Production-grade would add: Hungarian-algorithm assignment, predicted-velocity-aware matching, persistent Q-ridge tracing, and explicit core-merger volume conservation checks. |
| 5 | `cipher_overlay_volume.py` | Reads the cipher on internal structure. Per frame: project core centroids to (r, theta); histogram with N_bins=72 (5 deg) weighted by `|omega_y| * volume` (circulation surrogate); rFFT -> `|c_m|`; dominant m_dom = argmax over m>=1. Aggregates across the run via circulation-weighted average spectrum + mode of per-frame dominants. Reports `IN_VOCAB / PARTIAL_IN_VOCAB / OFF_VOCAB` against the pre-reg expectation (3D regime -> {3, 5}; 4D regime -> {2, 3, 4}). | **First cut by design.** The cipher overlay is intentionally a coarse readout to give the dataset a single number per regime. Iteration vectors once production data lands: (a) replace the histogram with a continuous angular kernel; (b) decompose by radial shell; (c) overlay tracked core *trajectories* and read the cipher on the temporal periodicity; (d) split signed-omega_y populations and read separately. |
| 6 | `validate_on_smoke.py` | End-to-end driver. Resolves a data source (`--run-dir` local, then spec rsync to `/root/basilisk_runs/smoke_vol_test/`, then non-disturbing scp slice of the running production run as fallback), then exercises modules 1-5 and prints staged diagnostics. | Production-friendly: re-runnable against any run dir for ingest sanity. |

### 3.1 Conventions
* All gradients use `np.gradient(field, dx, dy, dz)` -- 2nd-order central interior, 2nd-order at boundaries. Physical units throughout.
* Liquid mask: `f > 0.5` everywhere it appears (cores, helicity integral, Q ranges in reports).
* y axis is gravity-aligned (per engine `y_min = -VESSEL_H`, `y_max = 0`); omega_y is therefore the dominant rotational axis for any vertically-driven Faraday flow and its sign is the natural core-chirality flag.
* All per-frame outputs are JSON-serializable: Python builtins + lists; numpy scalars coerced to float/int explicitly.
* Each module is independently importable AND has a `__main__` CLI that takes a run dir.

## 4. How to invoke against a real production run

Once a run finishes on a Hetzner box (e.g. BOX-1 `dual_3d_C_s2/`, BOX-2 `dual_4d_E_s3/`):

```bash
# Pull the run (one-shot rsync, idempotent).
mkdir -p /root/dual_3d_C_s2
rsync -avz root@5.78.189.153:/root/basilisk_runs/dual_3d_C_s2/ /root/dual_3d_C_s2/

# Quick ingest sanity.
python read_volume.py /root/dual_3d_C_s2

# Full read.
python volume_derived_fields.py /root/dual_3d_C_s2
python vortex_cores.py     /root/dual_3d_C_s2 --q-frac 0.05 --out cores.json
python vortex_tracking.py  /root/dual_3d_C_s2 --max-dist-frac 0.25 --out tracks.json
python cipher_overlay_volume.py /root/dual_3d_C_s2 --regime 3d  --out cipher_vol.json
python cipher_overlay_volume.py /root/dual_3d_E_s3 --regime 4d  --out cipher_vol.json
```

Per-regime sweep summary (run after both boxes finish): the cipher overlay verdict + m_dom histograms across the 15 runs per regime become the dual-regime contrast for V_E in the pre-reg.

## 5. Smoke validation results (2026-05-29)

Two smoke targets were exercised because `/root/basilisk_runs/smoke_vol_test/` did not exist on BOX-2 at validation time.

### 5.1 Synthetic smoke fixture (32^3, 5 frames, R=0.04, h=0.02)
A locally-built fixture matching the spec's nominal smoke dimensions. The driving amplitude landed at `sin(pi * n)` for every saved frame, so the velocity field is essentially zero -- exactly the spec-anticipated "few or no real vortices form" case.

```
Module 1: shape=(5, 32, 32, 32, 4) n=32 dx=2.500e-03                    OK
Module 2: |omega|_max ~ 1e-16 (numerical noise) Q range ~ 1e-31         OK
Module 3: 0 cores in all 5 frames                                       OK
Module 4: 0 tracks, 0 events                                            OK
Module 5: m_dom_aggregate = 1, verdict = OFF_VOCAB                      OK
```
Pipeline runs cleanly without exception on a no-signal fixture.

### 5.2 Real production slice (128^3, first 3 frames of BOX-2 `dual_4d_A_s1`)
Pulled by scp (read-only; non-disturbing) from the running run.

```
Module 1: shape=(3, 128, 128, 128, 4) n=128 dx=6.250e-04                OK
Module 2 (per frame):
  t=00  |omega|_max=0           Q in [0, 0]                               (pre-drive IC)
  t=01  |omega|_max=4.68e+01    Q in [-8.5e2, +3.3e2]   Q>0 in liq=214435
  t=02  |omega|_max=1.10e+02    Q in [-2.5e3, +1.27e3]  Q>0 in liq=163457
  H_total ~ +-1e-10 m^4/s^2  (small; expected at t<=0.05 s)
Module 3: cores per frame: 0, 104, 99 (after min_cells=4 filter)
Module 4: 137 tracks, 48 events (mostly splits at frame 2 -- expected as new
          drive structure emerges from the IC)
Module 5: regime=4d vocab={2,3,4}; m_dom_aggregate=4 (IN_VOCAB);
          m_dom_mode_per_frame=22 (only 2 frames with cores; very small N);
          verdict = PARTIAL_IN_VOCAB
```

### 5.3 Sanity reads (NOT cipher claims)
* The pipeline correctly returns *nothing* on the pre-drive IC frame (t=0) and *something coherent* on the first driven frames -- so the IC handling is right.
* The aggregate spectrum picks out m=4 (in the 4D vocab) but the per-frame dominant of m=22 on frame 2 shows the readout is not robust on 2 frames with ~100 cores each at very early time. This is expected: vortices have not organized yet at t=0.05 s, and m_dom over thinly-populated bins is noisy. The full 80-frame run will have a meaningful aggregate.
* Q-criterion math validated analytically against rigid rotation u = (-Omega z, 0, Omega x): omega_y = -2Omega (matches: curl_y = du_x/dz - du_z/dx = -2Omega), Q = Omega^2, lambda_2 = -Omega^2.

## 6. What this pipeline does NOT yet do

Intentional first-cut limits, in priority order for the next iteration when production data lands:

1. **Trajectory-level cipher overlay.** The current overlay reads only spatial arrangement of cores per frame. Once tracks exist (we have the data), read the cipher on track periodicity and angular drift rate. V_D (network dynamics) is captured in tracks but not yet used by the cipher overlay.
2. **Network-topology contrast.** V_E (3D vs 4D distinguishability) is implicitly available via two `cipher_vol.json` files but no quantitative contrast metric (e.g. JS-divergence of `Cm` spectra) is built. Trivial to add once both regimes finish.
3. **Sign-split overlays.** The pre-reg explicitly contrasts surface chirality (drive-coupled, sign-flipping) with volume helicity (hypothesized drive-stable). The pipeline records sign(omega_y) per core but the cipher overlay aggregates magnitudes. Adding a signed-circulation version of `azimuthal_spectrum` would test this directly.
4. **Hungarian / velocity-aware tracker.** Greedy matching works at low core density; at production density (we already see ~100 cores per frame in early time) a global optimum reduces spurious splits.
5. **Hash-based provenance.** No run-config hash is currently embedded in the JSON outputs.

These are documented here so a reader of the eventual production read can see which assumptions still need an iteration before any cipher claim is made.

## 7. Audit-relevant notes

* The five modules contain **no cipher physics** beyond what is explicitly listed in section 4 of the pre-reg (regime vocab {3,5} vs {2,3,4}); they are pure measurement / readout. The cipher predictions are LOCKED at import time and not derived from data.
* No remote system was modified. All production-side files were read via `ssh ... 'test -f ...'` and `scp` -- no writes, no kills, no edits to `/root/basilisk_scripts/` on either box.
* No git commit was made by this build; the user will do the commit.
* Dual-update byte-exact md5 across the canonical and prometheus mirror (verified during this session); the architecture doc itself is dual-updated to both paths.

## 8. File manifest

`Applications/Cymatics/hetzner_driver/` (+ mirror `prometheus_research_group/geometric_wave_compute/scripts/basilisk_driver/`):
* `read_volume.py`
* `volume_derived_fields.py`
* `vortex_cores.py`
* `vortex_tracking.py`
* `cipher_overlay_volume.py`
* `validate_on_smoke.py`

This doc (dual-updated):
* `Cipher/v13/analyses/cipher_engine3_volume_pipeline_design_2026_05_29.md`
* `project_prometheus/time_ledger_theory/cipher_v13/analyses/cipher_engine3_volume_pipeline_design_2026_05_29.md`
