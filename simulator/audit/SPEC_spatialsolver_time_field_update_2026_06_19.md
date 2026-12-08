# Spec — `SpatialSolver` Update to the C_potential Time-Field (DRAFT FOR APPROVAL)

**Date:** 2026-06-19
**Status:** DRAFT — requires Jonathan's approval before any code is written.
**Fidelity anchor:** `Cipher/v13/THEORY_CORRECTIONS_C_POTENTIAL_TIME_CURVATURE_2026_06_19.md` (every change cites a Correction #).
**Target file:** `project_prometheus/prometheus_sim/src/prometheus_sim/dynamics/spatial_solver.py` (+ `apex_lag.py`, `config.py`, `cone_wave_engine.py`).
**Role in architecture:** the **time-field layer** of the hybrid engine. Carries C_potential as the *curve of time*; BASILISK carries the fluid expression inside the torus energy-capacity envelope.
**Discipline:** `[Take the Time to Get It Right]`, `[Test Description First]`, **emergent dynamics / parametric input-geometry** (see §0.1). **Verify against the actual code before each change — do not assume.** All changes additive/flagged so existing batches reproduce bit-exact when new flags are off.

## 0. Verified current state (read 2026-06-19)
2D FDTD wave solver on a single golden-ratio **cone** (r, θ). PDE:
`∂²u/∂t² = c_eff(r)²·[∂²ᵣ+(1/r)∂ᵣ+(1/(r²sin²α))∂²_θ]u − m_KG²u + ε·cos(Ωt)u − λu³ − γ(r)∂ₜu`.
- `c_eff(r)=ApexLag.spatial_wave_speed(r)=r/√(r²+r_apex²)` when `apex_lag_enabled`; else `c_eff≡1, γ≡0` (locked invariant).
- `γ(r)=ln(r/r_apex)·c_eff/(2·r_max·r)` — **emergent** dissipation from the apex phase-gradient. `ApexLag`: Δφ(r)=k·ln(r/r_apex), "apex lags base" = a literal time-lag.
- Single α, single dimension, single-sided; drive Ω constant/exp/linear; CFL `dt≤0.9·min(dr,r₀·dθ·sinα)/c_max`.
**Has the right primitives** (`c_eff` field + `ApexLag` time-lag + emergent γ). **Missing:** time-curvature framing, framerate, energy-budget tie, bidirectional mirror, constant-pulse source, multi-shell near-field nesting, cone↔torus map, parametric cipher entries.

### 0.1 The emergent / parametric line (governs everything below)
- **Parametric (imposed as input geometry, NOT a result):** the **entry points** where the pulse and the inter-shell overflow are injected, following each dimension's internal C_potential spiral topology — **3D = 2 entries (L-hand/R-hand, binary); 4D = 3 entries (trinary); 5D = per its topology.** A simulation cannot be expected to *discover* the entry geometry, so we set it as a boundary condition. This is legitimate setup, not painting-on.
- **Emergent (measured, never imposed):** the **swing** (the 4D rocking), the **cascade/overflow dynamics**, the per-shell organization, chirality. These are the results we test for.

## 1. Changes (each cites a Correction)

### U1 — `c_eff`+`apex_lag` = curve of TIME; add framerate  [Corr 1,2]
Treat `c_eff(r)`/`ApexLag` as **local time-rate (curve of time)**, not spatial speed (doc/comment rename `time_rate`/`c_potential_timecurve`; keep `c_eff` symbol). Introduce `framerate_D` per shell `{3D:1.000,4D:1.707,5D:1.750}` as base clock `c0`: `c_eff(r)=framerate_D·r/√(r²+r_apex²)`. Invariant: `apex_lag_enabled=False ⇒ c_eff=framerate_D` (framerate_D=1 ⇒ bit-exact to today). Config `framerate` (default 1.0).

### U2 — C_potential = energy-budget time-curve; equilibrium ASSUMED  [Corr 1,2,4]
- `C_potential(r)` = depth of the time-curve, set by the shell's **energy budget** (`energy_budget` config); document budget→framerate→C_potential and expose all three. **No spatial curvature** (container fixed; only the time-field curves — Corr 1, the AB/lensing discipline).
- **Energy equilibrium is ASSUMED, not simulated.** Because the tori are **liquid-full**, we take the dimension's energy equilibrium as already met — we do **not** model accumulation-to-threshold (the "fill then spill" / r=0.5 fill-gate is dropped as a *trigger*). Keep `r_dec(x)=r0+α·V(x)` as a **diagnostic field only** (to observe where the time-curvature peaks), not as the overflow gate.
- Keep emergent `γ(r)` as the in-shell self-limiting feedback (faithful damping).

### U3 — Bidirectional mirror within a dimension  [Corr 3]
Extend the single cone to `[-1]—[0]—[1] ||| [1]—[0]—[-1]` across a **physical plane** within the shell (paired field + mirror operator `M`; reversed copy = anti-pair, joined at the hidden third). **[+1] half = energy capacity** (sets C_potential/framerate); **[-1] half = frequency fine-structure** (high-k content low-res blurs into a "combined object"). Expose both halves separately. Config `bidirectional` (default False).

### U4 — Constant-pulse source; emergent bounding; swing is OBSERVED  [Corr 4,7]
- **Constant (continuous) pulse** at the parametric entries (U7) when `source_mode=constant_pulse`; never gated. Bounding **emergent** (γ + near-field decay + the assumed-equilibrium expression of U2/U5).
- **The swing is NOT imposed.** No rocking term. We measure whether it self-organizes, comparing against the **earlier-sim reference template**: the O_C phase-rocking statistic from `reprojected_modal_observables.py` (dominant-mode frame-to-frame phase-diff variance; reference range 0.40–2.08, mean-drift <0.2; m=1 dipole-tilt rocking). Config `source_mode={parametric_legacy|constant_pulse}`, `pulse_freq`, `pulse_amp`.

### U5 — Multi-shell nesting; bidirectional near-field coupling; overflow = continuous expression at equilibrium  [Corr 2,4,5]
- **N nested shells (Stage 1: 3D, 4D, 5D)**, each with its α, framerate, energy budget, C_potential, and parametric entries.
- **Coupling = near-field, not shared boundary:** decaying kernel across the gap; **decay length ℓ = the decoherence depth-bound**; **bidirectional** (overflow both inward [-1] and outward [+1] through the mirror). No shared wall/nodes.
- **Overflow map (revised — Corr 2,4):** because equilibrium is assumed (full liquid), overflow is a **continuous expression into the next shell**, NOT a threshold burst. Energy expresses from shell-N **into shell-(N±1) at that destination shell's parametric entries, following the destination's internal C_potential topology** (3D→4D enters at 4D's 3 trinary entries; 4D→5D at 5D's entries). `capture_fraction` (default ~0.30 expression strength — corpus structure sweet-spot, ≥0.5 over-saturates) + `coupling_kernel` + `decay_length` are knobs.
- **5D is the required overflow SINK for 4D:** without a downstream, the 4D shell is a reflecting boundary and its dynamics are distorted. 5D must be present so 4D reads true. Config `shells=[ShellSpec...]`, `coupling=NearFieldSpec(...)`.

### U6 — Cone ↔ torus map  [Corr 2,6]
Cone carries the C_potential **time-curve** (apex-lag native); torus (BASILISK) is the **energy-capacity envelope**. `geometry_map` adapter samples `c_eff(x)/C_potential(x)/r_dec(x)` on the torus grid; α→r/R via `1/(1+tanα)`. Hybrid contract: SpatialSolver advances the time-field; BASILISK reads it as local clock/decoherence for its fluid step; define exchange cadence + interpolation.

### U7 — Parametric per-shell entries (input geometry)  [Corr 6; §0.1]
Entries imposed as a **parameter** from spiral topology: **3D = 2 @180° (L/R, ±36°)** [LOCKED]; **4D = 3 trinary, 45° stagger (2 main + 1 internal)** [DERIVED/PREDICTED]; **5D = 3 @120°** [HYPOTHESIS]. Entries are BOTH the pulse-injection sites AND the near-field overflow-injection ports (U5). `entries=[(theta,pitch,handedness)]` per shell.

### U8 — Observable exports  [pre-reg]
Per snapshot: `C_potential(x)`, `c_eff(x)`, `r_dec(x)` (diagnostic), per-shell energy, **cross-shell transfer** (cascade), **swing signature** (dominant-mode phase-rocking, U4 statistic), **[-1] fine-structure spectrum**. Preserve `.t/.amplitudes/.velocities`.

## 2. Validation plan
1. **Regression invariant:** `framerate=1,bidirectional=False,source_mode=parametric_legacy` ⇒ **bit-exact** to current (the c_eff=1/apex-lag gotcha holds). Gate every change.
2. Apex-off ⇒ `c_eff=framerate`, γ=0.
3. CFL/stability at framerate 1.707/1.750, small r_apex.
4. Energy bookkeeping: budget→framerate→C_potential; continuous-expression overflow conserves energy across the near-field transfer.
5. **Unidirectional control** (`bidirectional=False`, multi-shell) ⇒ reproduces the prior stall (proves bidirectionality is the active ingredient).
6. New self-tests per field; existing self_test() unchanged.

## 3. Resolved decisions (this session)
- Overflow: **continuous expression at assumed equilibrium**, injected at the destination shell's topology entries (no fill-gate). ✔
- Injection geometry: **parametric** (3D binary L/R, 4D trinary, 5D per topology); swing **emergent**. ✔
- **5D included** as the overflow sink so 4D reads true. ✔
- Swing reference: the earlier O_C phase-rocking template. ✔
- **Open:** exact `capture_fraction`/kernel/`decay_length` values + mirror-plane orientation → frozen in the pre-reg's locked-config appendix after build+validation.

**Scoped to enable `test_bidirectional_torus_stage1_3d4d5d_2026_06_19.md`. Nothing built until approved.**
