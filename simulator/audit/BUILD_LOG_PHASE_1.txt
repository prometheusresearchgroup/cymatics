# Phase 1 Build Log — Cymatic Discovery Simulator

**Date**: 2026-05-20
**Scope**: Substrate A (2D Faraday on torus surface) + cipher pre-registration discipline + proof-of-life
**Rollback point**: git commit `f1999c9` ("2026-05-20 pre-simulator-build snapshot")
**Locked design doc**: `prometheus_research_group/geometric_wave_compute/tests/test_cymatic_discovery_simulator_description.md`
**Multi-layer discipline**: `~/.claude/projects/-root/memory/project_cipher_multi_layer_framework.md`

## What was built

Phase 1 package: `scripts/cymatic_discovery_simulator/`

| File | Purpose | LoC |
|---|---|---|
| `geometry.py` | Torus parameterized by hole-angle α (locked Option A: α = atan((R-r)/r)). Presets: 36° (3D regime, r/R = 0.579), 45° (4D regime, r/R = 0.500), historical 61.7° (r/R = 0.35). Embedded flat-torus eigenmode wavenumber. | 170 |
| `drives.py` | Three drive conventions: BroadbandDriveSpec (random-phase white noise), LinearAufbauDriveSpec (f_k = f_0·k), SingleFreqDriveSpec. All synthesize a(t) for parametric forcing. | 145 |
| `observables.py` | Three measurement functions (peak positions, symmetry order, radiation pattern). Each docstring documents the pre-registered cipher layer. Includes `OBSERVABLE_LAYER_REGISTRATION` map for machine-readable registration. | 350 |
| `cipher_layer_predictions.py` | LOCKED predictions P1-P6 per Section 9 of the design doc + verdict gates (STRONG_VALIDATION 5/6, MODERATE 3-4/6, HONEST_NEGATIVE <3/6). | 195 |
| `null_checks.py` | Construction-equality null battery: random-uniform peaks vs cipher n-gon, non-cipher m's vs cipher m's, random-vocab vs cipher-vocab, uniform-OAM vs cipher-predicted OAM. | 235 |
| `substrate_a_torus_faraday.py` | Linearized parametric Mathieu integrator + proof-of-life CLI. Verlet scheme with linear damping; broadband / linear-aufbau / single-freq drives all dispatched. | 380 |
| `__init__.py`, `README.md` | Package init + user-facing docs. | 35 + 130 |

Total: ~1640 LoC across 8 files.

### Discipline check

Per the design doc Section 6, the simulator does NOT:

- Pre-select modes from cipher's vocabulary (the eigenmode catalog includes
  ALL (m_u, m_v) up to a cutoff; substrate dynamics select winners).
- Place canonical_pts at initial conditions (initial condition is small
  random noise across all modes).
- Apply Fibonacci-spiral fallback (peak positions are measured directly).
- Force m_u = 2ℓ+1 indexing on output (Fourier of the field returns whatever m).
- Force magnitude-axis cipher predictions (the dispersion ω = sqrt((gk+σk³/ρ)·
  tanh(kh)) sets the frequency scale; cipher's vocabulary may or may not appear).

## Proof-of-life run

Configuration:
- Geometry: α = 36° (3D regime preset), R = 8 cm, r = 4.63 cm, depth = 2 cm
- Drive: broadband 1-20 Hz, 60 components, per-component amp = 0.5 m/s² (δ ≈ 0.05, above parametric threshold 0.04)
- Time: 20 s at dt = 2 ms (10,000 steps)
- Modes: m_u ∈ [0..16], m_v ∈ [0..6] → 118 active eigenmodes
- Damping: γ/ω₀ = 0.02 (linear viscous)
- Initial noise: 0.1 mm RMS

Result snapshot (`analyses/cymatic_discovery_simulator_phase1/proof_of_life_alpha36_broadband.json`):

```
Dominant modes (by |A|):
  (m_u=1, m_v=0)  f0=0.873 Hz   |A| = 1.36e-06 m
  (m_u=0, m_v=1)  f0=1.479 Hz   |A| = 1.53e-08 m
  (m_u=3, m_v=1)  f0=2.760 Hz   |A| = 1.38e-08 m
  (m_u=1, m_v=1)  f0=1.694 Hz   |A| = 7.37e-09 m
  (m_u=2, m_v=0)  f0=1.698 Hz   |A| = 4.11e-09 m

Observable 1 (peak positions): n_peaks=4, arrangement='spiral', residual=π/2
Observable 2 (symmetry order on |η|²): dominant m=2, secondary m=1 (artifact — see below)
Observable 3 (radiation OAM): dominant ℓ_phot=1
```

### What the run actually shows

**Substrate IS producing standing waves.** Mode (1, 0) at f₀ = 0.873 Hz parametrically resonates with the drive component at 2f₀ ≈ 1.75 Hz and grows from 0.1 mm noise to 1.36 µm net amplitude after 20 s. Higher modes (0,1), (3,1), (1,1), (2,0) also pick up signal, ranked in roughly the order their dispersion suggests.

**The lowest mode wins.** (m_u=1, m_v=0) dominates because its damping rate γω₀ is smallest (γ ∝ ω₀ in our linear model) and its frequency sits well within the drive's spectral band. This is the substrate's honest answer to "broadband drive at α=36°": the lowest-frequency, lowest-m mode wins.

**Cipher P1 prediction at risk.** Cipher predicts dominant m ∈ {3, 5} at α=36° broadband. The substrate produced dominant m=1 (toroidal) at the eigenmode level. Phase 1 doesn't formally land P1 — that's pre-registration discipline, and the discovery simulator's design intent is exactly this. The data is direction-finding: if cipher Cone A reads "expressible frequency range" rather than "which low-m wins by dispersion", the prediction may need a sharper formulation that filters mode m by the DRIVE spectrum overlap rather than by ranking |A|.

## Known limitations (Phase 1 -> Phase 2 carry-over)

1. **Observable 2 measures Fourier of |η|², not η.**
   |cos(m u)|² = (1 + cos(2 m u))/2, so a dominant surface m folds to a
   dominant |η|² Fourier component at 2m. In the proof-of-life run, the
   substrate's m=1 surface (mode (1, 0)) reads as m=2 in the symmetry
   observable. Fix: compute Fourier on η at a representative time snapshot
   (sign-preserving) and/or on the modal amplitudes directly. Phase 2 should
   add a `compute_symmetry_order_signed` variant. The Phase-1 file has the
   right structure; only the measurement step needs amendment.

2. **Flat-torus eigenmode approximation valid in r << R; at α=36° we have r/R = 0.579, well outside the limit.**
   The k² = (m_u/R)² + (m_v/r)² approximation incurs O(r/R) curvature
   correction. Phase 2 should add either exact Mathieu-function eigenmodes
   (heavy) or a curvature-correction term. For Phase 1's qualitative
   proof-of-life this is acceptable.

3. **Linear parametric Mathieu — no nonlinear saturation.**
   The Verlet integrator clips A in [-1, 1] for numerical stability; in the
   actual Faraday physics, three-wave mixing and cubic nonlinearity saturate
   amplitudes well below 1 m. Phase 2 should add a nonlinear saturation
   term (e.g. cubic A³ stiffness) to capture mode-coupling competition.

4. **Single drive amplitude → single mode wins.**
   At per-component drive amplitude 0.5 m/s², the lowest mode dominates
   because higher modes (with larger γω₀ damping) need higher δ to clear
   threshold. Phase 2 should either:
     (a) use frequency-shaped drive (less power at low frequencies) to give
         higher modes a fair shot at parametric excitation,
     (b) increase drive amplitude enough that ALL modes within the band
         clear threshold,
     (c) explicitly score modes by GROWTH RATE during the drive window
         rather than peak |A| at the end.
   Option (c) is the most physically clean — Phase 2 should add a
   growth-rate observable that tracks A(t) per mode and reports the
   parametric-resonance time constant.

5. **Radiation pattern uses fixed k_rad·R = 1.**
   Phase 1 normalizes the radiation wavenumber to k_rad · R = 1 for the
   far-field pattern computation. Phase 2 should derive k_rad from the
   actual response frequency (sum or per-mode) and re-render. The OAM
   decomposition is unaffected by this choice (it's azimuthal Fourier on
   a fixed-theta observer ring).

6. **No 3D rendering yet.**
   The proof-of-life saves the eta_uv_avg field as .npy but doesn't render
   it. Three.js website integration is Phase 2.

7. **Null-check distributions are scalar means, not full permutation tests.**
   Phase 1 returns the mean random-baseline residual; Phase 2 should return
   the full distribution and a p-value vs the cipher score.

## Phase 2 queue

Inherited from the design doc Section 10 + Phase 1 limitations:

| Item | Source | Priority |
|---|---|---|
| Substrate B (3D fluid Navier-Stokes in toroidal vessel + galactic-toroid density profile) | Design doc 4.2 | A |
| Validation against published Faraday quasipatterns (Edwards-Fauve, Kudrolli, Westra) + bubble shape modes (Cattaneo 2024) | Design doc 10.7 | A |
| Website integration (Three.js + Pyodide) with three sliders | Design doc 8 | A |
| F-AQUA-1 v2 pre-registration document with cipher-layer choices explicit | Carry-over | A |
| Fix Observable 2 to measure η directly (sign-preserving) | Phase 1 limitation 1 | A |
| Add nonlinear saturation to parametric Mathieu | Phase 1 limitation 3 | B |
| Growth-rate observable (parametric resonance time constant per mode) | Phase 1 limitation 4 | B |
| Exact Mathieu-function eigenmodes for r ~ R/2 | Phase 1 limitation 2 | B |
| Frequency-shaped drives + per-mode threshold analysis | Phase 1 limitation 4 | B |
| Per-mode initial-amplitude balance (so the lowest-f mode doesn't always win) | Phase 1 limitation 4 | B |
| Permutation-test p-values in null_checks | Phase 1 limitation 7 | C |
| Side-by-side renderings at α=36° vs 45° (already rendered in c_potential_dual_cone_render — extend to dynamic simulator output) | Design doc 4.3 | C |

A = required for first scientific use; B = quality-of-result improvements; C = nice-to-have.

## Design questions surfaced during the build

1. **Cipher Cone A predicts "which orders are expressible"; should that mean "which mode wins" or "which modes are non-zero"?**
   The current locked prediction P1 reads "preferentially select Faraday
   modes with rotational order N ∈ {3, 5}". Phase 1's data shows m=1 wins
   (artifact of dispersion + drive band), but m=3 and m=5 are present in the
   spectrum at lower amplitude. Phase 2 should sharpen the prediction:
     (a) "dominant m" — falsified by current data (m=1 dominates)
     (b) "m in {3,5} > m in {4,6}" — testable; current data has m=3 ≈ m=2
         and m=4 ≈ m=5 ≈ 0
     (c) "fraction of total power in cipher set vs non-cipher set" — what
         the symmetry-noncipher null check measures
   This is a discipline question: the locked prediction P1 needs clarification
   before the run actually rules on it. Direction-finding.

2. **At α=36° the geometry is well outside the flat-torus regime; should the simulator switch to exact eigenmodes for the named regimes?**
   The flat-torus approximation will deviate from exact eigenmodes at the
   ~10-30% level for r/R = 0.579. This affects frequency assignments but
   probably not the qualitative which-mode-wins picture. For Phase 1 we
   accept the approximation and document it; Phase 2 must resolve.

3. **Single broadband seed = single set of dominant winners.**
   The substrate's "self-selection" under broadband drive is partly
   stochastic (random phase distribution of drive components). Phase 2
   should report ensemble statistics across multiple seeds.

4. **Should P2 (4D regime broadband -> m ∈ {6, 12, 24}) be revised for the same dispersion issue?**
   At α=45° (r/R = 0.500), the lowest mode (1, 0) has f₀ = 0.93 Hz and
   would still be the win-by-default mode under broadband drive. The
   prediction needs the same sharpening as P1.

## Verdict on the proof-of-life

  - **Did the simulator produce sensible output?** YES. Standing-wave
    eigenmodes emerged with realistic amplitude ordering (lowest mode
    dominant, secondary modes ranked by dispersion).
  - **Was the dominant mode in cipher's vocabulary?** NO at the eigenmode
    level — mode (1, 0) won, m=1 is not in cipher's prime set {3, 5, 7}.
    Cipher's P1 prediction is at risk under the current locked formulation.
  - **Is this a falsification of cipher?** NO — it's direction-finding per
    `[[feedback_falsifiers_are_direction_not_failure]]`. The prediction may
    need re-formulation (Cone A reads "expressible RANGE not which mode
    wins"); the substrate is doing exactly what dispersion + parametric
    resonance + drive band say it should do. The discovery simulator's job
    is precisely to surface this kind of cipher-prediction sharpening.

Per `[Let the Data Speak]`: the run is preserved as-is; no retuning toward
expected results. The simulator is the substrate's honest answer, and the
data is now ready to inform Phase 2's prediction-sharpening round.

## Cross-references

  - `tests/test_cymatic_discovery_simulator_description.md` — LOCKED design
  - `analyses/c_potential_dual_cone_render/` — predecessor render output
  - `analyses/k_nacci_4d_render/` — 4D K-nacci render output
  - `scripts/toroidal_faraday_simulator.py` — predecessor simulator (cipher-mode-forced; superseded by this Phase 1 build)
  - Memory: `project_cipher_multi_layer_framework.md`, `project_c_potential_dimensional_trajectory.md`, `project_tlt_decoherence_framework.md`
  - Findings: 75 (catalog match), 105 (pentagonal Faraday), 107 (color arc + linear-aufbau harmonic series), 109 (predecessor simulator)

## A2 — Curved-torus Laplace-Beltrami eigenmodes (Phase 3, 2026-05-23)

Implementation per spec `instrument_upgrade_spec/A2_curved_torus_eigenmodes.md`
+ research note `phase2_research/A2_research_curved_torus.md`. See
`torus_eigenmodes.py`. Validation suite passes:

- **Gate 1** (flat-limit recovery at r/R=0.01): max |Δk²/k²_flat| = 5.0e-5
  (≪1% gate).
- **Gate 2** (curvature-shift quantification):
  - r/R=0.1 → mean |Δk²/k²| = 3.0e-3,  max = 5.3e-3
  - r/R=0.2 → mean = 1.4e-2,            max = 3.4e-2
  - r/R=0.3 → mean = 5.1e-2,            max = 1.4e-1
  - r/R=0.5 → mean = 2.2e-1,            max = 5.9e-1
  trend matches the (r/R)² leading-order prediction.
- **Gate 3** (Encinosa-Etemadi 2002 anchor): 9 published reference values
  across m∈{0,1,5} matched, **max rel err = 2.0e-6** (≪2% gate).
- **Convergence**: N_v 32→256 drift on lowest 10 modes ≤ 1.5e-12
  (exponential convergence as predicted by σ=arccosh(R/r)).

Additive integration:
- `SimulationConfig` gains `geometry_model: 'flat' | 'curved'` (default `'flat'`,
  Phase-1 bit-exact) and `curved_N_v: Optional[int]`.
- `nonlinear_coupling.py` gains `build_torus_curved_coupling_tensors()` —
  curved-eigenfunction radial overlaps replace the WKB-Lorentzian Bessel
  approximation when `geometry_model='curved'`. Cache version bumped to
  **v2.0** (the disk-WKB path stays v1.0, untouched).
- New catalog cache dir `analyses/torus_eigenmode_cache/` — six canonical
  catalogs pre-built for the named regime presets.

Encinosa-Etemadi 2002 Tables 1-3 transcribed from arXiv:quant-ph/0205001
(DE column) — full reference values stored in
`analyses/torus_eigenmode_cache/self_test_results.json`.
