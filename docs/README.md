# Cymatic Discovery Simulator — Phase 1

Substrate-honest test bed for cipher's symmetry-class predictions on a
C_potential-shape (torus) geometry, informed by the multi-layer cipher
framework + dimensional trajectory + nested-toroid framing.

**Pre-registered design**: `../../tests/test_cymatic_discovery_simulator_description.md`.
No code in this package modifies that design; any change to it requires a new
description doc.

**Cipher pre-registration discipline**: every observable is pre-registered
against a specific cipher layer per `project_cipher_multi_layer_framework.md`.
See `cipher_layer_predictions.py` for the LOCKED prediction set (P1-P6) and
verdict gates.

## What this package does

Substrate A (Phase 1, implemented):

  - Parameterize a torus by hole-angle α (Option A convention from the
    locked design doc Section 3): α = atan((R-r)/r).
  - Build the eigenmode catalog (m_u, m_v) up to a cutoff using the flat-
    torus approximation k² = (m_u/R)² + (m_v/r)².
  - Compute natural frequencies via gravity-capillary dispersion
    ω² = (g k + σ k³/ρ) tanh(k h).
  - Apply one of three drive conventions:
        * broadband (random-phase white noise)
        * linear-aufbau (f_k = f_0 · k)
        * single-frequency sweep (one drive at a time)
  - Time-integrate the linearized parametric Mathieu equations for each
    mode amplitude A_{m_u, m_v}(t) under the drive.
  - Measure three observables (cipher-layer-pre-registered):
        Observable 1 (peak positions)       -> Cone B layer
        Observable 2 (symmetry order)       -> Cone A layer
        Observable 3 (radiation pattern)    -> Cone B + dimensional-trajectory
  - Run construction-equality null checks for each observable.

Substrate B (Phase 2, queued): 3D fluid in toroidal vessel — Navier-Stokes
linearized with surface boundary condition, galactic-toroid density profile
for ℓ≥1 regime.

## Files

  - `geometry.py` — torus geometry parameterized by hole-angle α. Locked
    Option A convention.
  - `drives.py` — three drive conventions.
  - `observables.py` — three measurement functions + cipher-layer registration.
  - `cipher_layer_predictions.py` — LOCKED predictions P1-P6 + verdict gates.
  - `null_checks.py` — construction-equality null battery.
  - `substrate_a_torus_faraday.py` — Substrate A simulator + proof-of-life CLI.
  - `__init__.py` — package init.

## Run instructions

The proof-of-life run executes the locked default (α=36°, broadband drive):

```bash
cd /root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts
python3 cymatic_discovery_simulator/substrate_a_torus_faraday.py
```

Output is written to:
  `../analyses/cymatic_discovery_simulator_phase1/`

For custom configurations, use the package as a library:

```python
import sys
sys.path.insert(0, '/root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts')

from cymatic_discovery_simulator.geometry import TorusGeometry
from cymatic_discovery_simulator.drives import LinearAufbauDriveSpec
from cymatic_discovery_simulator.substrate_a_torus_faraday import (
    SimulationConfig, run_substrate_a,
)

# 4D regime
geometry = TorusGeometry.from_preset('4D_regime', R=0.08, depth_h=0.020)

# Linear-aufbau drive anchored at the lowest mode's Faraday frequency
drive = LinearAufbauDriveSpec(f0_hz=1.745, n_orders=6, amp=0.30)

config = SimulationConfig(
    geometry=geometry, drive=drive,
    t_end_s=20.0, dt_s=0.002,
    m_u_max=16, m_v_max=6,
)
out = run_substrate_a(config)

print(out.symmetry.dominant_m, out.symmetry.prime_purity)
print(out.peak.toroidal_arrangement, out.peak.ngon_residual_mean)
print(out.radiation.dominant_oam_l)
```

## Dependencies

  - numpy
  - python3.10+

No external runtime dependencies beyond numpy. The proof-of-life run does not
require matplotlib (writes JSON + .npy only). Rendering is Phase 2's website
integration (Three.js + Pyodide front end).

## What is and is NOT in Phase 1

In:
  - Substrate A (2D Faraday on torus surface)
  - All three drive conventions (broadband / linear-aufbau / single-freq)
  - All three observables (peak positions / symmetry order / radiation pattern)
  - Cipher-layer pre-registration baked into observables and predictions
  - Construction-equality null checks for each observable
  - Proof-of-life run that produces sensible standing-wave output

Not in (queued for Phase 2):
  - Substrate B (3D fluid in toroidal vessel)
  - Validation against published Faraday quasipatterns (Edwards-Fauve, Kudrolli,
    Westra) and bubble shape modes (Cattaneo 2024)
  - Website integration (Three.js + Pyodide front-end)
  - Pre-registration of F-AQUA-1 v2 (specific falsifier test built on Phase 1
    infrastructure)
  - Non-linear saturation in the parametric Mathieu integration (Phase 1
    clips A in [-1, 1] for stability)
  - Symmetry-order measurement on η directly (Phase 1 uses |η|² which folds
    m=1 surface into m=2 in the Fourier spectrum — see BUILD_LOG_PHASE_1.md
    section "Known limitations")
  - Exact (Mathieu-function) eigenmodes for r ~ R/2 (Phase 1 uses flat-torus
    approximation valid in r << R limit)

## Discipline anchors

  - `[Git History Before Building]` — commit before any code; rollback point
    is git commit f1999c9 (2026-05-20 pre-simulator-build snapshot).
  - `[Test Description First]` — design is locked at
    `tests/test_cymatic_discovery_simulator_description.md`.
  - `[Let the Data Speak]` — simulator outputs raw measurements; no
    cherry-picking or retuning toward expected results.
  - `[Take the Time to Get It Right]` — limitations documented rather than
    worked around silently.
  - Multi-layer cipher framework — every observable pre-registered to a
    specific cipher layer; null check mandatory.

See `BUILD_LOG_PHASE_1.md` for full build report.
