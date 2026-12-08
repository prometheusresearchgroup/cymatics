"""Substrate A — 2D Faraday on torus surface.

Per Section 4.1 of `tests/test_cymatic_discovery_simulator_description.md`:

    Surface = the 2D torus (toroidal angle u, poloidal angle v in [0, 2π]).
    Local hydrodynamics: gravity-capillary dispersion
        ω² = (g·k + σ·k³/ρ) · tanh(k·h)
    Flat-torus eigenmode approximation:
        k² = (m_u / R)² + (m_v / r)²
    Drive: vertical oscillation at frequency f_drive
    Faraday subharmonic: surface responds at f_drive / 2

This Phase-1 implementation uses the linearized parametric model on a
discrete set of eigenmodes (m_u, m_v) up to a cutoff. Each mode's amplitude
A_{m_u, m_v}(t) obeys

    d²A/dt² + 2γ dA/dt + ω₀²(m_u, m_v) [1 + δ(t)] A = 0

where δ(t) = a_drive(t) / g is the relative vertical-acceleration modulation
(Mathieu-style parametric forcing). γ is a damping rate set by viscous
dissipation. The drive δ(t) is supplied by `drives.py`.

CRITICAL DISCIPLINE per the design doc Section 6:
    - No cipher-derived mode pre-selection. We include the FULL eigenmode set
      up to (m_u_max, m_v_max); the substrate's response selects which ones
      grow.
    - No canonical_pts placement as initial condition. We start with small
      random initial-amplitude noise across all modes.
    - No Fibonacci-spiral fallback. Emergent peak positions are measured
      directly and only afterward compared to canonical_pts (if at all).
    - No m_u = 2ℓ+1 indexing on output. Peak symmetry orders are measured by
      Fourier of η around u; the observable function returns whatever m comes
      out.

Output: emergent η(u, v, t) field, the time-averaged |η|² for peak detection,
and the simulator's measurements via the observables module.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure relative imports work when run as a script.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from cymatic_discovery_simulator.geometry import (
    TorusGeometry,
    flat_torus_wavenumber,
)
from cymatic_discovery_simulator.drives import (
    BroadbandDriveSpec,
    LinearAufbauDriveSpec,
    SingleFreqDriveSpec,
    TwoFrequencyDriveSpec,
    DriveSpec,
    drive_type_tag,
    drive_label,
)
from cymatic_discovery_simulator.observables import (
    compute_peak_positions,
    compute_symmetry_order,
    compute_radiation_pattern,
    PeakPositionsResult,
    SymmetryOrderResult,
    RadiationPatternResult,
)
from cymatic_discovery_simulator.null_checks import run_null_checks_for_run, NullCheckResult
from cymatic_discovery_simulator.damping_models import (
    DAMPING_BULK_ONLY,
    DAMPING_FULL_STOKES,
    DAMPING_MODELS,
    damping_for_torus_catalog,
)
from cymatic_discovery_simulator.nonlinear_coupling import (
    NONLINEAR_CUBIC_PER_MODE,
    NONLINEAR_SKELDON_PORTER,
    NONLINEAR_MODELS,
)
from cymatic_discovery_simulator.torus_eigenmodes import (
    build_or_load_catalog as _build_or_load_curved_catalog,
    TorusEigenCatalog,
)


# ---------------------------------------------------------------------------
# Geometry-model identifier strings (A2)
# ---------------------------------------------------------------------------

GEOMETRY_FLAT = "flat"
GEOMETRY_CURVED = "curved"
GEOMETRY_MODELS = (GEOMETRY_FLAT, GEOMETRY_CURVED)


# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------

GRAVITY = 9.81  # m/s²
SURFACE_TENSION_WATER = 0.0728  # N/m
DENSITY_WATER = 1000.0  # kg/m³


# ---------------------------------------------------------------------------
# Simulation configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SimulationConfig:
    """Parameters that control one simulation run.

    Attributes
    ----------
    geometry : TorusGeometry
    drive : DriveSpec
        Broadband, linear-aufbau, or single-frequency drive.
    t_end_s : float
        Total simulation duration in seconds.
    dt_s : float
        Time step (must be much smaller than the highest active mode's period).
    n_u, n_v : int
        Spatial grid for evaluating η(u, v, t).
    m_u_max, m_v_max : int
        Highest (m_u, m_v) included in the eigenmode expansion. Default 16, 6
        gives 16·13 ≈ 200 modes — broad enough to span cipher's vocabulary
        without exploding compute.
    gamma_per_omega : float
        Damping coefficient γ/ω₀ (linear viscous dissipation). 0.01-0.05 is
        typical for cm-scale water systems.
    initial_noise_amp : float
        Initial-condition amplitude (m). Small random perturbation across all
        modes; lets parametric resonance pick its winners.
    seed : int
        RNG seed for initial-condition noise (and broadband drive).
    transient_skip_frac : float
        Fraction of the time series to discard before computing time-averaged
        observables (let transients die out).
    saturation : str
        Amplitude-blow-up control variant. ADDITIVE Phase-2 option:
          'clip'  — (DEFAULT, unchanged Phase-1 behaviour) hard np.clip of
                    the modal amplitudes to ±sat_amp_cap each step. Preserves
                    the discovery package's pre-registered Phase-1 path.
          'cubic' — weakly-nonlinear Landau saturation: each mode feels a
                    self-amplitude cubic damping term −β·ω₀²·|A|²·A that
                    smoothly arrests parametric growth (the standard
                    weakly-nonlinear Faraday closure). This makes
                    quasipatterns / superlattices physically reachable
                    instead of clip-flattened.
        Default is 'clip' so existing runs reproduce bit-for-bit.
    sat_amp_cap : float
        Hard clip bound (m) used only when saturation='clip'. Phase-1 used
        a hard-coded 1.0; exposed here without changing the default.
    sat_cubic_beta : float
        Landau cubic-saturation coefficient β (1/m²) used only when
        saturation='cubic'. The nonlinear term is −β·ω₀²·|A|²·A. β sets the
        equilibrium amplitude scale A_sat ≈ sqrt(growth_rate / (β·ω₀²)).
        Default 1.0e6 gives mm-scale saturated amplitudes for the cm-torus.
    """
    geometry: TorusGeometry
    drive: DriveSpec
    t_end_s: float = 10.0
    dt_s: float = 0.002
    n_u: int = 128
    n_v: int = 32
    m_u_max: int = 16
    m_v_max: int = 6
    gamma_per_omega: float = 0.02
    initial_noise_amp: float = 1.0e-6  # 1 µm
    seed: int = 0
    transient_skip_frac: float = 0.5
    saturation: str = "clip"
    sat_amp_cap: float = 1.0
    sat_cubic_beta: float = 1.0e6
    # --- Scientific-instrument upgrades (additive, 2026-05-23) ---------------
    # A1: damping_model — 'bulk_only' (default, Γ=2νk²) | 'full_stokes'
    # (Stokes-decomposed; on the periodic torus reduces to bulk_only BY
    #  PHYSICS — no walls/bottom to host a Stokes layer).
    damping_model: str = DAMPING_BULK_ONLY
    # Kinematic viscosity ν (m²/s) used by the per-mode damping models.
    # The original Phase-1 path uses gamma_per_omega·ω₀ for damping and does
    # NOT see this; only damping_model != 'bulk_only' OR explicit per-mode
    # consumers do. Default is water at 20°C.
    nu_kinematic: float = 1.0e-6
    # If True, use the new per-mode damping pipeline (Γ as a per-mode array
    # from damping_models) instead of the legacy gamma_per_omega·ω₀ uniform
    # damping. Default False preserves Phase-1 bit-for-bit.
    use_per_mode_damping: bool = False
    # A3: nonlinear_model — 'cubic_per_mode' (default, the existing Landau hack
    # if saturation='cubic'; or no nonlinearity if saturation='clip') |
    # 'skeldon_porter_full' (precomputed triad+quartet coupling).
    nonlinear_model: str = NONLINEAR_CUBIC_PER_MODE
    # Resonance windows for the Skeldon-Porter coupling (rad/s).
    sp_eps_2: float = 5.0
    sp_eps_3: float = 5.0
    # Safety caps for the sparse-coupling builder.
    sp_max_triples: int = 50_000
    sp_max_quartets: int = 50_000
    # When True under nonlinear_model='skeldon_porter_full', disable the
    # per-mode cubic self-saturation hack. This is the discriminating-physics
    # path for test 3: triad coupling alone must reach the 12-fold quasipattern.
    disable_self_saturation_cubic: bool = False
    # --- A2: curved-torus Laplace-Beltrami eigenmodes ----------------------
    # geometry_model — 'flat' (default, Phase-1 k^2 = (m_u/R)^2 + (m_v/r)^2)
    # | 'curved' (Laplace-Beltrami eigenproblem on the embedded torus surface,
    #            solved by Fourier pseudospectral collocation on v;
    #            see torus_eigenmodes.py and Encinosa-Etemadi 2002).
    # Default 'flat' preserves Phase-1 bit-for-bit.
    geometry_model: str = GEOMETRY_FLAT
    # Fourier grid size N_v for the curved eigenmode catalog.  Phase-2
    # research note A2 §3.2 recommends 64 for r/R<=0.5, 128 for 0.5<r/R<=0.7,
    # 256 + per-case validation past 0.7.  Auto-selected when None.
    curved_N_v: Optional[int] = None


# ---------------------------------------------------------------------------
# Eigenmode catalog
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EigenmodeEntry:
    m_u: int
    m_v: int
    k: float       # wavenumber (1/m)
    omega0: float  # natural angular frequency (rad/s)
    f0: float      # natural frequency (Hz)


def _gravity_capillary_omega(k: float, depth_h: float) -> float:
    """Gravity-capillary dispersion: returns omega from k (rad/s)."""
    g_term = GRAVITY * k
    sigma_term = SURFACE_TENSION_WATER * k ** 3 / DENSITY_WATER
    omega0_sq = (g_term + sigma_term) * math.tanh(k * depth_h)
    if omega0_sq <= 0.0:
        return 0.0
    return math.sqrt(omega0_sq)


def build_eigenmode_catalog_flat(geometry: TorusGeometry,
                                  m_u_max: int, m_v_max: int
                                  ) -> List[EigenmodeEntry]:
    """Build the FLAT-torus (m_u, m_v) catalog (Phase-1 behaviour, unchanged).

    For each (m_u, m_v) with at least one nonzero index, compute:
        k = sqrt((m_u / R)² + (m_v / r)²)
        ω₀² = (g k + σ k³ / ρ) · tanh(k · depth_h)

    The (0, 0) mode is excluded (no spatial structure).
    """
    catalog: List[EigenmodeEntry] = []
    for m_u in range(0, m_u_max + 1):
        for m_v in range(0, m_v_max + 1):
            if m_u == 0 and m_v == 0:
                continue
            k = flat_torus_wavenumber(m_u, m_v, geometry)
            omega0 = _gravity_capillary_omega(k, geometry.depth_h)
            if omega0 <= 0.0:
                continue
            f0 = omega0 / (2.0 * math.pi)
            catalog.append(EigenmodeEntry(m_u=m_u, m_v=m_v, k=k,
                                            omega0=omega0, f0=f0))
    return catalog


def _select_curved_N_v(r_over_R: float, override: Optional[int]) -> int:
    """Pick N_v per the A2 research note §3.2 recommendation.

    User override wins.  Otherwise: 32 for r/R<=0.1, 64 for r/R in
    (0.1, 0.5], 128 for r/R in (0.5, 0.7], 256 past 0.7 (with a
    per-case-validate flag in the simplifications list).
    """
    if override is not None:
        if override % 2 != 0:
            raise ValueError(f"curved_N_v must be even; got {override}")
        return int(override)
    if r_over_R <= 0.1:
        return 32
    if r_over_R <= 0.5:
        return 64
    if r_over_R <= 0.7:
        return 128
    return 256


def build_eigenmode_catalog_curved(geometry: TorusGeometry,
                                    m_u_max: int, m_v_max: int,
                                    N_v: Optional[int] = None,
                                    ) -> Tuple[List[EigenmodeEntry],
                                                TorusEigenCatalog]:
    """Build the CURVED-torus catalog from the Laplace-Beltrami solver (A2).

    Loads (or builds + caches) the eigenmode catalog under
    `analyses/torus_eigenmode_cache/cache_R{R}_r{r}.nc`, then maps the
    (m, n) eigenmodes onto the same EigenmodeEntry container the rest
    of the substrate consumes.  The interpretation: m_u <- m (toroidal
    index, exact), m_v <- n (poloidal eigenmode index — labels the lowest
    n_max poloidal modes by k^2 ordering, NOT the Cartesian-product index
    of the flat catalog).  The k entry carries sqrt(k^2_{m, n}) from the
    curved solver, so ω₀ comes from the gravity-capillary dispersion at
    the corrected k.

    The (m, n) = (0, 0) trivial constant mode is excluded.
    """
    R, r = geometry.R, geometry.r
    N_v_used = _select_curved_N_v(r / R, N_v)
    # n_max counts the lowest k^2-ordered poloidal eigenmodes per m.
    # m_v_max + 1 includes the trivial m_v = 0 leg, matching the flat
    # convention's m_v in 0..m_v_max.
    n_max = max(1, m_v_max + 1)
    catalog_nc = _build_or_load_curved_catalog(
        R=R, r=r, m_max=m_u_max, n_max=n_max, N_v=N_v_used,
    )
    entries: List[EigenmodeEntry] = []
    for m in range(m_u_max + 1):
        for nn in range(n_max):
            k_sq = catalog_nc.k_sq[m, nn]
            # Drop the trivial constant mode (m=0, k^2=0).
            if m == 0 and abs(k_sq) < 1e-20:
                continue
            if k_sq <= 0.0:
                continue
            k = math.sqrt(k_sq)
            omega0 = _gravity_capillary_omega(k, geometry.depth_h)
            if omega0 <= 0.0:
                continue
            f0 = omega0 / (2.0 * math.pi)
            entries.append(EigenmodeEntry(m_u=m, m_v=nn, k=k,
                                           omega0=omega0, f0=f0))
    return entries, catalog_nc


def build_eigenmode_catalog(geometry: TorusGeometry,
                              m_u_max: int, m_v_max: int,
                              geometry_model: str = GEOMETRY_FLAT,
                              curved_N_v: Optional[int] = None,
                              ) -> List[EigenmodeEntry]:
    """Build the (m_u, m_v) catalog up to the cutoff with their ω₀ frequencies.

    Parameters
    ----------
    geometry_model : str
        'flat'   — Phase-1 default. k² = (m_u/R)² + (m_v/r)². Bit-for-bit
                   identical to the pre-A2 catalog.
        'curved' — A2 upgrade. k² and f_n(v) from the proper Laplace-Beltrami
                   eigenproblem on the embedded torus, via
                   torus_eigenmodes.build_or_load_catalog.
    curved_N_v : Optional[int]
        Fourier grid size for the curved solver.  None -> auto by r/R.
    """
    if geometry_model == GEOMETRY_FLAT:
        return build_eigenmode_catalog_flat(geometry, m_u_max, m_v_max)
    if geometry_model == GEOMETRY_CURVED:
        entries, _ = build_eigenmode_catalog_curved(
            geometry, m_u_max, m_v_max, N_v=curved_N_v,
        )
        return entries
    raise ValueError(
        f"geometry_model must be in {GEOMETRY_MODELS}, got "
        f"{geometry_model!r}")


# ---------------------------------------------------------------------------
# Time-integration of parametric Mathieu modal equations
# ---------------------------------------------------------------------------

@dataclass
class ModalState:
    """Time-evolving modal amplitudes."""
    catalog: List[EigenmodeEntry]
    A: np.ndarray   # shape (n_modes,), instantaneous amplitudes
    A_dot: np.ndarray
    # Optional time history for post-hoc spectral analysis.
    A_history: List[np.ndarray] = field(default_factory=list)
    t_history: List[float] = field(default_factory=list)
    # A2: curved-torus eigenmode catalog (only populated when
    # geometry_model='curved'). Used by reconstruct_eta_field to expand
    # eta(u, v) on the actual f_n(v) eigenfunctions instead of cos(n*v).
    curved_eigen_catalog: Optional["TorusEigenCatalog"] = None


def evolve_substrate(config: SimulationConfig) -> ModalState:
    """Time-integrate the modal amplitudes A_{m_u, m_v}(t) under the drive.

    Uses a second-order Verlet-like scheme:
        A_{n+1} = 2 A_n - A_{n-1} - dt² · [ω₀² (1 + δ_n) A_n + 2 γ ω₀ (A_n - A_{n-1})/dt]
    (a leapfrog with linear damping baked in).

    Amplitude-blow-up control (ADDITIVE Phase-2 variant, config.saturation):
      'clip'  — DEFAULT, unchanged Phase-1 behaviour: hard np.clip each step.
      'cubic' — weakly-nonlinear Landau saturation: an extra restoring term
                −β·ω₀²·|A|²·A is added inside the Verlet update. This is the
                standard weakly-nonlinear Faraday closure (cf. Skeldon &
                Porter 2011 amplitude equations). Parametric growth is
                smoothly arrested at A_sat instead of being flattened to the
                clip bound, so quasipatterns / superlattices form physically.
                No np.clip is applied in the 'cubic' path (a generous NaN-
                guard cap at 1e3·sat_amp_cap remains purely as a numerical
                safety net and is far above any physical amplitude).
    """
    if config.geometry_model not in GEOMETRY_MODELS:
        raise ValueError(
            f"geometry_model must be in {GEOMETRY_MODELS}, got "
            f"{config.geometry_model!r}")
    # A2: optionally fetch the curved-torus eigenmode catalog (used both for
    # the (k, omega0) catalog AND for the SP coupling radial overlaps).
    curved_catalog_nc: Optional[TorusEigenCatalog] = None
    if config.geometry_model == GEOMETRY_CURVED:
        catalog, curved_catalog_nc = build_eigenmode_catalog_curved(
            config.geometry, config.m_u_max, config.m_v_max,
            N_v=config.curved_N_v,
        )
    else:
        catalog = build_eigenmode_catalog_flat(
            config.geometry, config.m_u_max, config.m_v_max,
        )
    n_modes = len(catalog)
    omega0 = np.array([e.omega0 for e in catalog])
    omega0_sq = omega0 ** 2

    # --- A1 Stokes BL damping (additive) ------------------------------------
    # Default path: gamma_per_omega·ω₀ (Phase-1 uniform-relative). The new
    # per-mode damping pipeline activates only when use_per_mode_damping=True
    # OR damping_model != 'bulk_only'. PHYSICAL HONESTY: on the periodic torus
    # there are no walls or bottom; 'full_stokes' here reduces to bulk_only
    # by physics (damping_for_torus_catalog returns Γ_bulk = 2νk²).
    if config.damping_model not in DAMPING_MODELS:
        raise ValueError(
            f"damping_model must be in {DAMPING_MODELS}, got "
            f"{config.damping_model!r}")
    if config.use_per_mode_damping or config.damping_model != DAMPING_BULK_ONLY:
        dr = damping_for_torus_catalog(
            catalog, nu=config.nu_kinematic, model=config.damping_model,
        )
        gamma = dr.gamma  # per-mode Γ (1/s) — Γ_bulk on the periodic torus
    else:
        gamma = config.gamma_per_omega * omega0  # legacy per-mode damping

    saturation = config.saturation
    if saturation not in ("clip", "cubic"):
        raise ValueError(
            f"saturation must be 'clip' or 'cubic', got {saturation!r}")
    beta = config.sat_cubic_beta
    nan_guard = 1.0e3 * config.sat_amp_cap  # cubic-path numerical safety only

    # --- A3 Skeldon-Porter coupling (additive) ------------------------------
    if config.nonlinear_model not in NONLINEAR_MODELS:
        raise ValueError(
            f"nonlinear_model must be in {NONLINEAR_MODELS}, got "
            f"{config.nonlinear_model!r}")
    sp_tensors = None
    if config.nonlinear_model == NONLINEAR_SKELDON_PORTER:
        # The torus catalog uses (m_u, m_v); the Skeldon-Porter Bessel-disk
        # formula in nonlinear_coupling.py keys on a single azimuthal m. We
        # adapt by treating m_u as the azimuthal index (the torus's primary
        # angular direction); the secondary index m_v acts as a radial-like
        # label. Selection rules m_j = m_k ± m_l are exact for the torus's
        # angular direction. Build tensors once per geometry.
        #
        # A2 — when geometry_model='curved' AND the curved eigenmode catalog
        # is available, use the CURVED-eigenfunction radial overlap path
        # (true poloidal triple/quartet integrals with the surface weight),
        # which REPLACES the WKB-Lorentzian Bessel approximation (Phase-1's
        # ~30%-accurate disk fallback).  Cache version bumped 2.0 to flag
        # the path-divergence on disk.
        if (config.geometry_model == GEOMETRY_CURVED
                and curved_catalog_nc is not None):
            from cymatic_discovery_simulator.nonlinear_coupling import (
                build_torus_curved_coupling_tensors, coupling_force,
            )
            sp_tensors = build_torus_curved_coupling_tensors(
                catalog,
                R=config.geometry.R, r=config.geometry.r,
                g=GRAVITY,
                sigma_st=SURFACE_TENSION_WATER,
                rho=DENSITY_WATER,
                curved_eigen_catalog=curved_catalog_nc,
                eps_2=config.sp_eps_2,
                eps_3=config.sp_eps_3,
                max_triples=config.sp_max_triples,
                max_quartets=config.sp_max_quartets,
                geometry_tag=f"torus_R={config.geometry.R}_r={config.geometry.r}"
                             f"_h={config.geometry.depth_h}_N={n_modes}"
                             f"_Nv={curved_catalog_nc.N_v}",
                normalize_chi=not config.disable_self_saturation_cubic,
            )
        else:
            # Legacy disk-Bessel WKB path (geometry_model='flat').  Cache
            # tag still v1.0 — unchanged from Phase-1.
            from cymatic_discovery_simulator.nonlinear_coupling import (
                build_disk_coupling_tensors, coupling_force, geometry_tag,
            )
            # Wrap each EigenmodeEntry into an object with .m, .k, .omega0
            # attrs that build_disk_coupling_tensors expects.
            class _ModeAdapter:
                __slots__ = ("m", "k", "omega0")
                def __init__(self, m, k, om):
                    self.m = m; self.k = k; self.omega0 = om
            sp_catalog = [_ModeAdapter(e.m_u, e.k, e.omega0) for e in catalog]
            sp_tensors = build_disk_coupling_tensors(
                sp_catalog,
                R=config.geometry.R,
                g=GRAVITY,
                sigma_st=SURFACE_TENSION_WATER,
                rho=DENSITY_WATER,
                eps_2=config.sp_eps_2,
                eps_3=config.sp_eps_3,
                max_triples=config.sp_max_triples,
                max_quartets=config.sp_max_quartets,
                geometry_tag=f"torus_R={config.geometry.R}_r={config.geometry.r}"
                             f"_h={config.geometry.depth_h}_N={n_modes}",
                normalize_chi=not config.disable_self_saturation_cubic,
            )
        # If self-saturation cubic is disabled, prune the diagonal χ_{jjjj}
        # entries so only off-diagonal triad/quartet coupling remains.
        if config.disable_self_saturation_cubic:
            sp_tensors.chi_quartets = [
                (j, k, l, m, c) for (j, k, l, m, c)
                in sp_tensors.chi_quartets
                if not (j == k == l == m)
            ]

    rng = np.random.default_rng(config.seed)
    A_prev = rng.normal(0.0, config.initial_noise_amp, size=n_modes)
    A_curr = A_prev.copy()

    # Build full time array.
    n_steps = int(round(config.t_end_s / config.dt_s))
    t_arr = np.arange(n_steps + 1) * config.dt_s

    # Pre-synthesize a(t) once.
    a_drive_t = config.drive.synthesize(t_arr)
    delta_t = a_drive_t / GRAVITY  # δ(t) for parametric forcing

    history_idx_step = max(1, n_steps // 1000)  # ~1000 snapshots maximum
    state = ModalState(catalog=catalog, A=A_curr.copy(),
                       A_dot=np.zeros_like(A_curr),
                       curved_eigen_catalog=curved_catalog_nc)

    dt = config.dt_s
    # Lazily import the SP force-evaluator only if needed.
    if sp_tensors is not None:
        from cymatic_discovery_simulator.nonlinear_coupling import coupling_force
    for step in range(1, n_steps + 1):
        delta = delta_t[step - 1]
        # Effective omega² at this step: ω₀² (1 + δ).
        omega_eff_sq = omega0_sq * (1.0 + delta)
        # Verlet with damping (Newmark-beta-style).
        # A_{n+1} = (2 - dt² ω_eff² - 2 γ dt) A_n + (2 γ dt - 1) A_{n-1}
        # Damping factor C = 2 γ dt.
        C = 2.0 * gamma * dt

        if saturation == "cubic":
            # Weakly-nonlinear Landau saturation. The linear restoring force
            # ω_eff²·A is augmented by a cubic self-term +β·ω₀²·|A|²·A which
            # acts as an amplitude-dependent stiffening: as |A| grows the
            # effective frequency rises and the mode detunes off the
            # parametric tongue, smoothly arresting growth at the saturated
            # amplitude A_sat. This is the standard weakly-nonlinear Faraday
            # closure (cubic Landau term). |A|² uses A_curr (explicit), which
            # keeps the scheme second-order and the term sign-definite.
            if config.disable_self_saturation_cubic:
                restoring = omega_eff_sq * A_curr
            else:
                restoring = omega_eff_sq * A_curr + (
                    beta * omega0_sq * (A_curr * A_curr) * A_curr)
            # A3 Skeldon-Porter coupling force (subtractive on the LHS, i.e.
            # added to the RHS of d²A/dt² = -ω²A - 2ΓȦ + F[j]). coupling_force
            # returns F[j]; in Verlet form (...) = -dt²·restoring + dt²·F.
            if sp_tensors is not None:
                F_sp = coupling_force(A_curr, sp_tensors)
                A_next = (2.0 * A_curr - (1.0 - C) * A_prev
                          - dt * dt * restoring + dt * dt * F_sp)
            else:
                A_next = (2.0 * A_curr - (1.0 - C) * A_prev
                          - dt * dt * restoring)
            A_next /= (1.0 + C)
            A_prev = A_curr
            A_curr = A_next
            # No physical clip in the cubic path — saturation is dynamical.
            # Numerical-only NaN guard, set far above any physical amplitude.
            np.clip(A_curr, -nan_guard, nan_guard, out=A_curr)
        else:
            # 'clip' — Phase-1 behaviour, UNCHANGED. Hard-clip blow-up modes
            # (linear parametric resonance grows exponentially; clip prevents
            # NaN propagation).
            if sp_tensors is not None:
                # Skeldon-Porter coupling in the clip path is permitted — it
                # adds the triad+quartet RHS contribution. Clip still applies
                # as a numerical safety net.
                F_sp = coupling_force(A_curr, sp_tensors)
                A_next = ((2.0 - dt * dt * omega_eff_sq) * A_curr
                          - (1.0 - C) * A_prev + dt * dt * F_sp)
            else:
                A_next = ((2.0 - dt * dt * omega_eff_sq) * A_curr
                          - (1.0 - C) * A_prev)
            A_next /= (1.0 + C)
            A_prev = A_curr
            A_curr = A_next
            np.clip(A_curr, -config.sat_amp_cap, config.sat_amp_cap,
                    out=A_curr)

        if step % history_idx_step == 0:
            state.A_history.append(A_curr.copy())
            state.t_history.append(step * dt)

    state.A = A_curr
    state.A_dot = (A_curr - A_prev) / dt
    return state


# ---------------------------------------------------------------------------
# Reconstruct η(u, v, t) field from modal state
# ---------------------------------------------------------------------------

def reconstruct_eta_field(state: ModalState,
                            n_u: int, n_v: int
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct η(u, v) at the final time step from modal amplitudes.

    FLAT path (Phase-1, geometry_model='flat'):
        η(u, v) = Σ_{m_u, m_v} A_{m_u, m_v} · cos(m_u · u + m_v · v)

    CURVED path (A2, geometry_model='curved'):
        η(u, v) = Σ_{m, n} A_{m, n} · cos(m · u) · f_n(v)
    where f_n(v) is the Laplace-Beltrami eigenfunction interpolated from
    the catalog's collocation grid via periodic Fourier interpolation.
    """
    u_grid = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False)
    v_grid_out = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
    if state.curved_eigen_catalog is None:
        # Flat / Phase-1 path — unchanged.
        U, V = np.meshgrid(u_grid, v_grid_out, indexing="ij")
        eta = np.zeros_like(U, dtype=float)
        for entry, amp in zip(state.catalog, state.A):
            if abs(amp) < 1e-15:
                continue
            eta += amp * np.cos(entry.m_u * U + entry.m_v * V)
        return u_grid, v_grid_out, eta

    # Curved path — expand on actual f_n(v) eigenfunctions.  Interpolate
    # f_n from the catalog grid (v_grid_cat) to v_grid_out via periodic
    # Fourier interpolation (np.interp is C^0; for spectral accuracy we
    # use a Fourier resample if the grids match; otherwise np.interp is OK
    # since f_n is smooth).
    cat = state.curved_eigen_catalog
    v_grid_cat = cat.v_grid
    eta = np.zeros((n_u, n_v), dtype=float)
    cos_mu_table = {m: np.cos(m * u_grid) for m in {e.m_u for e in state.catalog}}
    for entry, amp in zip(state.catalog, state.A):
        if abs(amp) < 1e-15:
            continue
        f_n_grid = cat.f_grid[entry.m_u, entry.m_v]   # on v_grid_cat
        # Periodic-aware nearest interpolation by FFT resample when the
        # output grid is an integer multiple/divisor; else periodic linear.
        if n_v == cat.N_v:
            f_n_out = f_n_grid
        else:
            f_n_out = np.interp(
                v_grid_out, v_grid_cat, f_n_grid, period=2.0 * math.pi,
            )
        cos_mu = cos_mu_table[entry.m_u]
        # cos(m*u) f_n(v) outer-product into the (u, v) grid.
        eta += amp * cos_mu[:, None] * f_n_out[None, :]
    return u_grid, v_grid_out, eta


def reconstruct_time_averaged_eta_sq(state: ModalState,
                                       config: SimulationConfig
                                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-average |η(u, v, t)|² over the post-transient window.

    Returns u_grid, v_grid, mean_eta_squared (n_u, n_v).
    """
    n_history = len(state.A_history)
    if n_history == 0:
        u_grid, v_grid, eta = reconstruct_eta_field(state, config.n_u, config.n_v)
        return u_grid, v_grid, eta ** 2

    skip = int(config.transient_skip_frac * n_history)
    u_grid = np.linspace(0.0, 2.0 * math.pi, config.n_u, endpoint=False)
    v_grid = np.linspace(0.0, 2.0 * math.pi, config.n_v, endpoint=False)
    U, V = np.meshgrid(u_grid, v_grid, indexing="ij")

    # Precompute basis once.  FLAT path: cos(m_u u + m_v v).  CURVED path
    # (A2): cos(m u) · f_n(v) using the curved eigenfunctions, interpolated
    # to the output v_grid if needed.
    basis_array = np.empty(
        (len(state.catalog), config.n_u, config.n_v), dtype=float)
    if state.curved_eigen_catalog is None:
        for i, entry in enumerate(state.catalog):
            basis_array[i] = np.cos(entry.m_u * U + entry.m_v * V)
    else:
        cat = state.curved_eigen_catalog
        for i, entry in enumerate(state.catalog):
            f_n_grid = cat.f_grid[entry.m_u, entry.m_v]
            if config.n_v == cat.N_v:
                f_n_out = f_n_grid
            else:
                f_n_out = np.interp(
                    v_grid, cat.v_grid, f_n_grid, period=2.0 * math.pi,
                )
            cos_mu = np.cos(entry.m_u * u_grid)
            basis_array[i] = cos_mu[:, None] * f_n_out[None, :]

    sum_eta_sq = np.zeros((config.n_u, config.n_v), dtype=float)
    n_used = 0
    for A in state.A_history[skip:]:
        # Reconstruct η at this snapshot.
        eta_snap = np.einsum("i,ijk->jk", A, basis_array)
        sum_eta_sq += eta_snap ** 2
        n_used += 1

    if n_used == 0:
        # Fall back to final state.
        u_grid, v_grid, eta = reconstruct_eta_field(state, config.n_u, config.n_v)
        return u_grid, v_grid, eta ** 2

    mean_eta_sq = sum_eta_sq / n_used
    return u_grid, v_grid, mean_eta_sq


# ---------------------------------------------------------------------------
# Run-and-measure helper
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunOutput:
    config: SimulationConfig
    state: ModalState
    u_grid: np.ndarray
    v_grid: np.ndarray
    eta_uv_avg: np.ndarray
    peak: PeakPositionsResult
    symmetry: SymmetryOrderResult
    radiation: RadiationPatternResult
    null_checks: Dict[str, NullCheckResult]
    dominant_modes: List[Tuple[int, int, float]]  # (m_u, m_v, |A|)


def run_substrate_a(config: SimulationConfig) -> RunOutput:
    """Run Substrate A: evolve modes, compute observables, run null checks.

    Returns a RunOutput with all measurements ready for reporting.
    """
    state = evolve_substrate(config)
    u_grid, v_grid, eta_uv_avg = reconstruct_time_averaged_eta_sq(state, config)

    peak = compute_peak_positions(eta_uv_avg, u_grid, v_grid)
    symmetry = compute_symmetry_order(eta_uv_avg, u_grid)

    # For the radiation pattern we need a single η(u, v) snapshot (not |η|²).
    _, _, eta_snapshot = reconstruct_eta_field(state, config.n_u, config.n_v)
    radiation = compute_radiation_pattern(
        eta_snapshot.astype(complex), u_grid, v_grid, config.geometry,
    )

    # Determine the regime label from alpha.
    regime = _alpha_to_regime_label(config.geometry.alpha_deg)
    nulls = run_null_checks_for_run(peak, symmetry, radiation, regime)

    # Top modes by amplitude.
    amps = np.abs(state.A)
    order = np.argsort(amps)[::-1]
    dominant_modes = []
    for idx in order[:10]:
        e = state.catalog[idx]
        dominant_modes.append((e.m_u, e.m_v, float(amps[idx])))

    return RunOutput(
        config=config,
        state=state,
        u_grid=u_grid,
        v_grid=v_grid,
        eta_uv_avg=eta_uv_avg,
        peak=peak,
        symmetry=symmetry,
        radiation=radiation,
        null_checks=nulls,
        dominant_modes=dominant_modes,
    )


def _alpha_to_regime_label(alpha_deg: float) -> str:
    """Map alpha to the closest named regime for null-check book-keeping."""
    candidates = (
        (0.0, "bicone_limit"),
        (36.0, "3D_regime"),
        (45.0, "4D_regime"),
        (61.7, "canonical_toroidal"),
        (75.0, "standard_donut"),
    )
    return min(candidates, key=lambda c: abs(alpha_deg - c[0]))[1]


# ---------------------------------------------------------------------------
# CLI entry point — proof-of-life
# ---------------------------------------------------------------------------

def main():
    """Phase-1 proof-of-life: alpha=36° broadband drive."""
    import json

    output_dir = (_THIS_DIR.parent.parent / "analyses" /
                   "cymatic_discovery_simulator_phase1")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Cymatic Discovery Simulator — Phase 1 proof of life")
    print(f"Output dir: {output_dir}\n")

    # Locked default geometry: 3D regime preset (alpha = 36°), R = 8 cm.
    geometry = TorusGeometry.from_preset("3D_regime", R=0.08, depth_h=0.020)
    print(geometry)

    # Locked default drive: broadband 1-20 Hz (covers Faraday-subharmonic
    # frequencies 2·f0 for the lowest 20 eigenmodes of the 8 cm torus). Per-
    # component acceleration amplitude 0.5 m/s² gives δ = 0.051 > parametric
    # threshold 2γ/ω = 0.04 at ω/ω = 1, so each component CAN parametrically
    # excite the matched mode. Total RMS across 60 components: sqrt(60)/2 ≈ 4
    # m/s², well within the typical lab-shaker range.
    drive = BroadbandDriveSpec(
        f_low_hz=1.0, f_high_hz=20.0,
        amp=0.5, n_components=60, seed=0,
    )
    print(f"Drive: {drive_label(drive)} ({drive_type_tag(drive)})")

    config = SimulationConfig(
        geometry=geometry,
        drive=drive,
        t_end_s=20.0,         # 20 s lets parametric resonance compete with damping
        dt_s=0.002,
        n_u=128,
        n_v=32,
        m_u_max=16,
        m_v_max=6,
        gamma_per_omega=0.02,
        initial_noise_amp=1.0e-4,  # 0.1 mm initial — well within linear regime
        seed=0,
        transient_skip_frac=0.5,
    )

    print(f"Modes: m_u in [0..{config.m_u_max}], m_v in [0..{config.m_v_max}]")
    print(f"Time:  {config.t_end_s} s at dt={config.dt_s*1000} ms "
          f"({int(config.t_end_s/config.dt_s)} steps)")
    print()
    print("Evolving substrate...")
    out = run_substrate_a(config)
    print("done.\n")

    # Report.
    print("=" * 78)
    print("DOMINANT MODES (top 10 by |A|)")
    print("=" * 78)
    print(f"  {'m_u':>4} {'m_v':>4} {'f0_Hz':>10} {'|A|':>14}")
    for (m_u, m_v, amp) in out.dominant_modes:
        # Look up f0 from catalog.
        f0 = next(e.f0 for e in out.state.catalog
                    if e.m_u == m_u and e.m_v == m_v)
        print(f"  {m_u:>4} {m_v:>4} {f0:>10.3f} {amp:>14.6e}")
    print()

    print("=" * 78)
    print("OBSERVABLE 1 — PEAK POSITIONS")
    print(f"  cipher layer pre-registered: {out.peak.cipher_layer_tested}")
    print("=" * 78)
    print(f"  n_peaks                : {out.peak.n_peaks}")
    print(f"  toroidal arrangement   : {out.peak.toroidal_arrangement}")
    print(f"  ngon residual (rad)    : {out.peak.ngon_residual_mean:.4f}")
    print()

    print("=" * 78)
    print("OBSERVABLE 2 — EMERGENT SYMMETRY ORDER")
    print(f"  cipher layer pre-registered: {out.symmetry.cipher_layer_tested}")
    print("=" * 78)
    print(f"  dominant m             : {out.symmetry.dominant_m}")
    print(f"  secondary m            : {out.symmetry.secondary_m}")
    print(f"  prime-vocab purity     : {out.symmetry.prime_purity:.3f}")
    print("  azimuthal power spectrum (m = 0..15):")
    spec = out.symmetry.spectrum_m
    for m in range(min(16, len(spec))):
        bar = "#" * int(40 * spec[m] / (max(spec[1:]) + 1e-18))
        print(f"    m={m:>2}: {spec[m]:>12.6e}  {bar}")
    print()

    print("=" * 78)
    print("OBSERVABLE 3 — RADIATION PATTERN (OAM)")
    print(f"  cipher layer pre-registered: {out.radiation.cipher_layer_tested}")
    print("=" * 78)
    print(f"  dominant OAM ℓ_phot    : {out.radiation.dominant_oam_l}")
    print("  OAM power spectrum (ℓ = 0..12):")
    for l, p in zip(out.radiation.oam_modes, out.radiation.oam_powers):
        bar = "#" * int(40 * p / (max(out.radiation.oam_powers[1:]) + 1e-18))
        print(f"    ℓ={l:>2}: {p:>12.6e}  {bar}")
    print()

    print("=" * 78)
    print("NULL CHECKS (construction-equality)")
    print("=" * 78)
    for label, nc in out.null_checks.items():
        verdict = "cipher BEATS null" if nc.cipher_beats_null else "cipher does NOT beat null"
        print(f"  {label}:")
        print(f"    cipher_score = {nc.cipher_score:.4f}")
        print(f"    null_score   = {nc.null_score:.4f}")
        print(f"    margin       = {nc.margin:+.4f} -> {verdict}")
        print(f"    note: {nc.notes}")
    print()

    # Persist machine-readable results.
    result_payload = {
        "config": {
            "alpha_deg": geometry.alpha_deg,
            "r_over_R": geometry.aspect_ratio,
            "R_m": geometry.R, "r_m": geometry.r, "depth_m": geometry.depth_h,
            "drive_type": drive_type_tag(drive),
            "drive_label": drive_label(drive),
            "t_end_s": config.t_end_s, "dt_s": config.dt_s,
            "n_u": config.n_u, "n_v": config.n_v,
            "m_u_max": config.m_u_max, "m_v_max": config.m_v_max,
        },
        "dominant_modes": [
            {"m_u": m_u, "m_v": m_v, "amp": amp}
            for (m_u, m_v, amp) in out.dominant_modes
        ],
        "peak_positions": {
            "n_peaks": out.peak.n_peaks,
            "toroidal_arrangement": out.peak.toroidal_arrangement,
            "ngon_residual_mean": out.peak.ngon_residual_mean,
            "cipher_layer": out.peak.cipher_layer_tested,
        },
        "symmetry_order": {
            "dominant_m": out.symmetry.dominant_m,
            "secondary_m": out.symmetry.secondary_m,
            "prime_purity": out.symmetry.prime_purity,
            "spectrum_m": list(out.symmetry.spectrum_m),
            "cipher_layer": out.symmetry.cipher_layer_tested,
        },
        "radiation_pattern": {
            "dominant_oam_l": out.radiation.dominant_oam_l,
            "oam_modes": list(out.radiation.oam_modes),
            "oam_powers": list(out.radiation.oam_powers),
            "cipher_layer": out.radiation.cipher_layer_tested,
        },
        "null_checks": {
            label: {
                "cipher_score": nc.cipher_score,
                "null_score": nc.null_score,
                "cipher_beats_null": nc.cipher_beats_null,
                "margin": nc.margin,
                "notes": nc.notes,
            }
            for label, nc in out.null_checks.items()
        },
    }
    out_json = output_dir / "proof_of_life_alpha36_broadband.json"
    out_json.write_text(json.dumps(result_payload, indent=2))
    print(f"Wrote: {out_json}\n")

    # Persist the eta squared map (for visual inspection later).
    np.save(output_dir / "eta_uv_avg_alpha36_broadband.npy", out.eta_uv_avg)
    print(f"Wrote: {output_dir / 'eta_uv_avg_alpha36_broadband.npy'}")


if __name__ == "__main__":
    main()
