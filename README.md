# cymatics

Simulated **cymatics** — the patterns vibration draws in plates and fluids — used as a
pre-registered test bed for the symmetry predictions of my *cipher* framework (part of
[Time Ledger Theory](https://prometheusresearch.tech)).

The question is simple to state: when you drive a plate, a torus of fluid, or a 3D fluid volume,
do the symmetries that emerge match what the cipher predicts — or only what the container's own
shape forces? Every observable is registered against a specific prediction *before* the run, and
each run has construction-equality null checks so that a "match" the setup would produce anyway
doesn't count.

## Three engines

| Engine | Substrate | Code |
|---|---|---|
| **1 — Chladni** | 2D vibrating plates (clamped n-gons, square), FEM eigenmodes, O(x) pattern galleries across the elements | `engines/chladni_*.py`, `engines/engine1_*.py` |
| **2 — Faraday** | Parametrically driven fluid surface on a torus parameterized by hole-angle; Mathieu-equation mode integration | `simulator/` (`substrate_a_torus_faraday.py`, `torus_eigenmodes.py`, `drives.py`, `observables.py`, `null_checks.py`), `engines/engine2_*.py` |
| **3 — Basilisk** | Full 3D two-phase Navier-Stokes ([Basilisk](http://basilisk.fr)) — surface chirality, internal vortex networks, helicity | `simulator/hetzner_driver/` (C solvers `torus_twophase.c`, `torus_emergent.c`, dispatch + volume analysis: vorticity, Q-criterion, vortex tracking) |

`simulator/cipher_layer_predictions.py` holds the locked predictions and verdict gates.
`simulator/audit/` holds the pre-registered test descriptions and build logs.

## Results — honest summary

| Run | Verdict |
|---|---|
| Engine 1, Chladni 24-gon plate | **Structural observation only** — elements cluster into 4 pattern groups; not load-bearing (one weighting of several; substrate-specific). |
| Engine 2, Faraday torus per-element pilot | **Honest negative** — matched the pre-locked failure mode. |
| Engine 3, Basilisk chirality pilot | Pass on P1, partial on P2 — **N = 1, pending replication**. One earlier claim was **retracted** (a NaN-handling bug in the observable). |
| Engine 3, dual-regime volume sweep (30 runs) | Pipeline works; a rich, time-evolving vortex network is real. The apparent symmetry match (m = 4) is **confounded by the square simulation box's own 4-fold symmetry** — **not promoted**. |
| Fix for the confound | Two-phase torus solver with a non-square boundary — built and validated; production comparison is the open next step. |

Full write-ups, including the internal contrarian audits, are in `findings/`.
Result summaries and figures are in `results/`; raw volume data (~150 GB) is not included.

## Running

```bash
python -m venv .venv && .venv/bin/pip install numpy scipy matplotlib
.venv/bin/python simulator/substrate_a_torus_faraday.py      # Engine 2 proof-of-life
```

Engine 3 needs a Basilisk install (`qcc`); the dispatch scripts expect a remote compute box
(addresses redacted as `<BOX1_IP>`/`<BOX2_IP>`). Some scripts carry absolute paths from the
original server.

## Notes

Independent research, no formal physics training; much of the code was written with an AI coding
assistant (Claude) under my direction and review. Negative and retracted results are kept on
purpose — they are the most useful part of the record.
