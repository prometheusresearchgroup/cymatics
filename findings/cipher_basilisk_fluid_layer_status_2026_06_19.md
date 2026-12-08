# BASILISK Fluid-Expression Layer — Status + Next Steps

**Date:** 2026-06-19
**Status:** Option A (two-phase torus) BUILT + VALIDATED on BOX-2. Option B (fully-filled single-phase) written as next steps.
**Role:** the fluid-expression layer of the hybrid engine (vector vortex field, where handedness/chirality physically live — per the handedness literature review `handedness_observational_literature_review_2026_06_19.md`: MEASURE emergent handedness, do NOT impose it). Pairs with the time-field layer (`spatialsolver`) for the bidirectional-torus experiment.
**Drivers:** `Applications/Cymatics/hetzner_driver/torus_twophase.c` (Option A) and `torus_emergent.c` (Option B WIP).

---

## The geometry fix (why this exists)
The May-30 box sweep's internal m=4 / m=8 vortex arrangement was confounded by the **square simulation box's 4-fold symmetry** (`cipher_engine3_dual_regime_volume_dynamics_finding_2026_06_19.md` §6.1). The fix: replace the square box with a curved (toroidal) embedded vessel so any azimuthal structure is the physics, not the box.

## OPTION A — two-phase torus (BUILT + VALIDATED)
- **`torus_twophase.c`**: embedded torus tube (`embed.h`, level-set `r − √((√(x²+z²)−R)² + y²)`), two-phase water/air (`two-phase.h` + `tension.h`), liquid layer + free surface inside the tube (axis vertical → liquid pools azimuthally-uniformly), **Faraday vertical drive (non-chiral, so handedness must EMERGE)**, volume dump `(u.x,u.y,u.z,f)` in the `read_volume.py` format.
- **Validated on BOX-2:** compiles; advances stably; Faraday energy grows monotonically (ke 0 → 6.6e-5 → 1.0e-4 → 1.9e-4 over 0.35 s); finite throughout (nan=0); volume frames dump correctly. The gas phase provides compliance, so there is **no singular-pressure problem** (unlike the fully-filled single-phase cavity, below).
- **Kills the m=4 box artifact** (circular torus cross-section, no 4-fold). Output feeds the existing vortex/helicity/chirality pipeline (`vortex_cores.py`, `volume_derived_fields.py` helicity, `cipher_overlay_volume.py`).
- **Tradeoff (honest):** a free surface inside the tube, not fully filled — a reasonable first geometry-fix step, and close to the original cymatics experiment.

### Debugging journey (for the record)
Fully-filled single-phase torus (`torus_emergent.c`) crashed three ways from one root — a degenerate config. Fixes that landed and are reusable: (1) `grid/octree.h` for 3D; (2) acceleration must use `face vector av[]; a = av;` then write `av` (centered.h's `a` defaults to the constant `zerof` → "trying to modify a constant field"); (3) `disable_fpe(FE_DIVBYZERO|FE_INVALID)` — the embed metric's masked 0/0 in solid cells otherwise traps as SIGFPE; (4) `DT` cap (u=0 ⇒ no CFL limit ⇒ default DT=1e30 blows up). After all four, the fully-enclosed single-phase cavity still SIGSEGVs in the first pressure solve (singular Neumann pressure + embed partial cells). Hence the two-phase pivot.

## OPTION B — fully-filled single-phase torus (NEXT STEPS)
The user's design intent (fully-filled, no free surface) is the fidelity upgrade once the two-phase pipeline yields results. Make the singular-pressure cavity tractable via one of:
1. **Pressure pin** — anchor the pressure at one reference cell (or subtract the mean each solve) to remove the pure-Neumann null space. Lowest-cost; standard for closed incompressible domains.
2. **Artificial compressibility** — a slight relief term (∂p/∂t + c²∇·u = 0, or a weak source) so the pressure system is non-singular; relax c² toward incompressible.
3. **Two-phase with a thin gas relief pocket** — keep the tube ~fully liquid with a small gas inclusion that provides compliance; closest to "fully filled" while reusing the robust two-phase path.
Pursue (1) first (cheapest), validate against the Option-A two-phase results, then promote if it converges.

## Next steps (ordered)
1. **Production runs of Option A on BOX-2** — 4D (R=0.04, r/R=0.5, α=45°, drive 8.488/16.077/17.971 Hz) and 3D (r/R=0.579, α=36°) regimes, ≥3 seeds, maxlevel 8–9, MPI; volume dump.
2. **Emergent-handedness analysis** — run the vortex/helicity/chirality pipeline: does the curved torus show a NET L/R asymmetry (helicity sign, `sign_omega_y` bias) that the square box's artifact masked? Is the azimuthal arrangement now free of the forced m=4? (The pre-reg observables V_A–V_E, plus a chirality observable.)
3. **Couple the time-field** (U6 `export_time_field()` → modulate the BASILISK drive/clock per shell) once Option A single-shell is characterized.
4. **Option B** (fully-filled, above) as the fidelity upgrade.
5. Internal contrarian audit → external when API restored.

## Provenance
- Drivers: `Applications/Cymatics/hetzner_driver/torus_twophase.c`, `torus_emergent.c` (on BOX-2 `/root/basilisk_scripts/`).
- Analysis pipeline: `read_volume.py`, `volume_derived_fields.py`, `vortex_cores.py`, `vortex_tracking.py`, `cipher_overlay_volume.py`, `analyze_run_volume.py`.
- Anchors: dual-regime box finding (§6.1 box-symmetry confound); handedness literature review; THEORY_CORRECTIONS time-curvature doc.
