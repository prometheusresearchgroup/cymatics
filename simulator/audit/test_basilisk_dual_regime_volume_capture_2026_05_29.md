# Test Description — BASILISK Dual-Regime Sweep with Internal Volume Capture

**Test ID:** TLT-CYM-DUAL-VOL-001
**Date locked:** 2026-05-29
**Status:** PRE-REGISTERED — predictions locked BEFORE dispatch per `[Test Description First]`, `[Outcome Agnostic — Data Shows What It Shows]`
**Supersedes data of:** TLT-CYM-4D-001 (surface-only; volume field discarded)
**Engine:** Engine 3 — BASILISK full Navier-Stokes 3D fluid, `run_faraday.py` @ commit ≥ 864d0c52 (volume_dump event)

---

## 1. Motivation

The prior 4D-regime sweep saved only the free-surface η; the internal velocity field was computed by BASILISK (used for AMR) then discarded. The cipher reading of η is an OUTER-structure read — the same layer Engines 1 (Chladni) and 2 (Faraday torus) already confirmed. This sweep captures the **internal volume velocity field** so we can test whether the bulk flow organizes into a structured, time-evolving vortex network and whether that internal structure reads through the cipher — the question the liquid engine was built to answer.

Two regimes are run so the internal structure can be compared across the cipher's 3D→4D substrate boundary.

## 2. Configuration

### 2.1 Regimes (geometry from `cipher_layer_predictions.py` + `geometry.py` NAMED_PRESETS)

| Regime | cone α | cipher r/R | cylinder R, h (h/R) | mode family |
|---|---|---|---|---|
| **4D** (re-run) | 45° | 0.500 | R=0.040, h=0.020 (0.500) | 24-cell / isoclinic {2,3,4} |
| **3D** (new) | 36° | 0.579 | R=0.040, h=0.02316 (0.579) | pentagonal / K-nacci {3,5} |

R held at 0.040 m for both (controlled comparison; only aspect ratio + mode family vary).

### 2.2 Drive conditions (5 per regime × 3 seeds = 15 runs/regime; 30 total)

**4D regime** (drives locked in TLT-CYM-4D-001, recomputed eigenfreqs at R=0.04/h=0.02):
| Cond | kind | f (Hz) | amp | target |
|---|---|---|---|---|
| A | single | 8.488 | 5.0 | (2,1) |
| B | single | 16.077 | 5.0 | (3,2) |
| C | two_freq 3:2 | 8.488 + 12.732 | 3+3 | Edwards-Fauve @A |
| D | two_freq 3:2 | 16.077 + 24.115 | 3+3 | Edwards-Fauve @B |
| E | single | 17.971 | 5.0 | (4,2) |

**3D regime** (drives derived this session, eigenfreqs at R=0.04/h=0.02316, pentagonal {3,5}, 5:3 K-nacci composites):
| Cond | kind | f (Hz) | amp | target |
|---|---|---|---|---|
| A | single | 10.547 | 5.0 | (3,1) |
| B | single | 13.773 | 5.0 | (5,1) |
| C | two_freq 5:3 | 10.547 + 17.578 | 3+3 | K-nacci @A |
| D | two_freq 5:3 | 13.773 + 22.955 | 3+3 | K-nacci @B |
| E | single | 16.081 | 5.0 | (3,2) |

### 2.3 Common numerical params
`--dim 3 --duration-s 2.0 --output-dt-s 0.025 --maxlevel 7 --minlevel 4 --out-grid-n 64 --material water --dump-volume --volume-grid-n 128`

- **Volume capture:** (u.x, u.y, u.z, f) on a 128³ Cartesian grid over the liquid box each frame (~67 MB/frame, ~5.4 GB/run). Float64, loop order ix-iy-iz, fields ux uy uz f (see `vol_meta.txt`).
- **Execution:** SERIAL (no `--use-mpi`). The volume_dump uses plain `interpolate()` + single-file write, valid only single-process. ~2–4 hr/run wall + ~11 min volume overhead.
- **Seed:** the 2026-05-27 init fix is active — seeds set distinct m=3,5,7 angular IC phases → genuine seed variance (fixes the prior N=5 collapse).

### 2.4 Dispatch
One regime per box, parallel: BOX-1 (8c, 162 G free) ← 3D regime; BOX-2 (16c, 510 G free) ← 4D regime. ~15 serial runs/box ≈ ~2 days. Storage 81 G/regime fits both.

## 3. Observables

### 3.1 Surface (continuity with prior work) — pump-projected v2
O_A dominant structural mode ∈ vocab; O_B recursive trinality; O_C F120 rocking (now measurable — per-frame modal re-projection); O_D even symmetry; O_E OAM ℓ=2. Per `compare_eta_to_cipher_v2_pump_projected.py`.

### 3.2 Internal volume (NEW — the purpose of this sweep)
Computed downstream from the volume field (extractor to be built):
- **V_A — vorticity field** ω = ∇×u; identify coherent vortex cores via Q-criterion (Q>0) and λ₂.
- **V_B — core arrangement** vs drive: azimuthal count/arrangement of vortex cores.
- **V_C — volume helicity** density h = u·ω and integrated ∫u·(∇×u)dV (the bulk chirality — the proper discriminator vs the drive-coupled surface chirality).
- **V_D — network dynamics** over time: vortex-core tracking; do cores migrate / merge / entrain neighbors (an evolving network graph: nodes=cores, edges=interaction)?
- **V_E — cross-regime contrast**: does 3D (pentagonal) vs 4D (24-cell) produce distinguishable network topology?

## 4. Pre-registered expectations (OUTCOME-AGNOSTIC — data shows what it shows)

These are hypotheses to test, NOT pass/fail gates. The sweep is run to FIND OUT.

1. Internal flow forms **discrete coherent vortex cores** (Q>0 islands), not diffuse vorticity. [If false: the "network" mental model is wrong — equally informative.]
2. Core azimuthal arrangement **reflects the drive's cipher mode order** (3D: 3-/5-fold flavored; 4D: 2-/3-/4-fold flavored).
3. Volume helicity is **more structured / drive-stable** than the surface chirality (which was drive-coupled, sign-flipping).
4. Cores exhibit **time-evolving interaction** (merge / co-rotate / migrate) — a dynamic, not static, network.
5. 3D vs 4D regimes are **distinguishable** in internal network topology.

## 5. Discipline & honesty constraints
- N=15/regime but effective N depends on confirming seeds now vary (verify post-run).
- Internal-dynamics observables are exploratory; no cipher pass/fail predetermined.
- Volume extractor + vortex-tracking tooling to be built + audited before any claim.
- Internal contrarian audit → external (Gemini + Grok) before promotion per `[Audit Protocol]`.

## 6. Provenance
- Engine: `Applications/Cymatics/hetzner_driver/run_faraday.py` (commit 864d0c52) + GWC mirror.
- Geometry/predictions: `Applications/Cymatics/geometry.py`, `cipher_layer_predictions.py`.
- 3D drive derivation: `compute_eigenfreqs.py --R 0.04 --h 0.02316`, this session.
- Prior surface read + failure analysis: `analyses/cipher_engine3_basilisk_pump_projected_structural_read_2026_05_29.md`.
