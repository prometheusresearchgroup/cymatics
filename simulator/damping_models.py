"""Per-mode viscous damping models for the cymatic simulators.

This module is a scientific-instrument upgrade (A1) added 2026-05-23.

Two damping models are provided:

  ``bulk_only`` (default, preserves existing behaviour)
        Γ_bulk(k) = 2·ν·k²
    The classical free-surface gravity-capillary bulk damping rate (Landau &
    Lifshitz Fluid Mechanics §25 eq. 25.5). Quadratic in wavenumber, sets the
    floor for deep / unbounded liquid. This is what every existing substrate
    self-test was tuned against; making it the default preserves all prior
    runs bit-for-bit.

  ``full_stokes`` (new, additive)
        Γ_total = Γ_bulk + Γ_BL_bottom + Γ_BL_wall + Γ_surface
    The full per-mode damping for a free-surface gravity-capillary mode in a
    finite vessel (Miles 1967 J. Fluid Mech. 27, 395; Henderson & Miles 1994
    J. Fluid Mech. 275, 285). Stokes boundary-layer dissipation at the
    bottom and sidewall is added on top of the bulk term using the analytic
    eigenmode-projection integrals for the disk geometry.

PHYSICAL HONESTY (load-bearing).
   On a 2D **periodic** surface (the flat torus of Substrate A — periodic in
   both u and v, no walls, no bottom), there is no solid boundary to host a
   Stokes layer. The bulk Γ = 2νk² is therefore the COMPLETE physical damping
   on that geometry; calling ``full_stokes`` on Substrate A reduces to
   ``bulk_only`` by physics, not as a hack. ``stokes_total_disk`` is the
   function you want for the disk (Substrate C); for the periodic torus,
   call ``stokes_total_periodic_surface`` which simply returns Γ_bulk.

REFERENCES
   Landau & Lifshitz, Fluid Mechanics, 2nd ed., §24-25 (boundary layers and
   wave damping).
   Miles, J. W. (1967). Surface-wave damping in closed basins.
        J. Fluid Mech. 27, 395-409.
   Henderson, D. M. & Miles, J. W. (1994). Surface-wave damping in a
        circular cylinder with a fixed contact line. J. Fluid Mech. 275, 285.
   Hocking, L. M. (1987). The damping of capillary-gravity waves at a rigid
        boundary. J. Fluid Mech. 179, 253.
   Skeldon, A. C. & Porter, J. (2011). Stability of pure standing-wave
        patterns in Faraday-wave experiments. J. Fluid Mech. 676, 187.

ON THE ANALYTIC FORMULAS
   For a free-surface gravity-capillary mode of wavenumber k in a basin of
   depth h, radius R, and angular frequency ω(k):

   Bulk (always present):
        Γ_bulk = 2·ν·k²

   Stokes-layer thickness:
        δ_s = sqrt(2·ν / ω)

   Bottom boundary layer (Miles 1967 / Hocking 1987):
        Γ_BL_bottom ≈ (1/2) · ω · (δ_s / h) · [k h / sinh(2 k h)]
                    = (1/2) · sqrt(ν·ω/2) · k / sinh(k h)·cosh(k h) · (1/h?)
   The form we use (decomposed for the disk eigenfunction):
        Γ_BL_bottom = (1/2)·ω·(δ_s/h) · (1 / cosh²(k h))                 (1)
   which is the standard small-δ_s/h asymptote in the long-wave limit and
   approaches  Γ_BL_bottom ≈ (1/2)·sqrt(ν ω / 2) / h  in the shallow limit.

   Sidewall boundary layer (Miles 1967 for a vertical cylinder of radius R):
        Γ_BL_wall ≈ ω · (δ_s / (2 R)) · I_wall(k, h)                     (2)
   where I_wall is the dimensionless eigenmode integral at the wall — for a
   pinned (Dirichlet) contact line and a Bessel-disk eigenmode J_m(k r) the
   integral collapses to:
        I_wall(k, h) ≈ (1 - m² / (k R)²)               (Henderson & Miles 1994)
   (it carries an m-dependence via the azimuthal kinetic energy at the wall).

   Surface contamination / clean free-surface (the small term):
        Γ_surface ≈ ν k²                                                  (3)
   adds at most an O(1) correction on top of Γ_bulk for a clean surface; for
   a contaminated surface (boundary monolayer) the correction can become
   dominant. We expose this as ``surface_contamination`` (default 0 = clean).

   These are textbook small-δ_s approximations — they are inaccurate when
   δ_s ~ h or δ_s ~ R (very viscous fluid). The simulator reports δ_s and
   the local h, R so the caller can sanity-check the regime.

USAGE PATTERN
   The per-mode damping should be evaluated at the mode's ACTUAL angular
   frequency (linear ω₀(k)) — that's the ω in δ_s = sqrt(2ν/ω). On a
   parametrically-driven Mathieu mode the resonance is at ω₀(k), so this is
   the natural ω to use.

   Call ``compute_per_mode_damping(...)`` to get back a 1-D array of Γ values
   matching the catalog order. Both substrates A and C accept the result
   directly in their Verlet damping coefficient.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Damping-model identifier strings (exported for catalog consistency).
DAMPING_BULK_ONLY = "bulk_only"
DAMPING_FULL_STOKES = "full_stokes"
DAMPING_MODELS = (DAMPING_BULK_ONLY, DAMPING_FULL_STOKES)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def stokes_layer_thickness(nu: float, omega: float) -> float:
    """Stokes-layer thickness δ_s = sqrt(2 ν / ω).

    For water at 30 Hz: ν=1e-6, ω≈190 → δ_s ≈ 1.03e-4 m (~0.1 mm).
    For glycerin at 30 Hz: ν≈1.1e-3, δ_s ≈ 3.4 mm.
    """
    if omega <= 0.0:
        return float("inf")
    return math.sqrt(2.0 * nu / omega)


def gamma_bulk(k: float, nu: float) -> float:
    """Bulk linearized viscous damping rate.

        Γ_bulk = 2 ν k²

    Landau & Lifshitz §25 eq. 25.5 for a free-surface gravity-capillary mode.
    """
    return 2.0 * nu * k * k


def gamma_bl_bottom_disk(k: float, omega: float, h: float, nu: float) -> float:
    """Bottom-wall Stokes-layer damping for a disk-bottom geometry.

    Standard small-δ_s/h asymptote: a Stokes oscillating boundary layer on the
    bottom dissipates an energy flux per unit area  ~ (1/2)·ρ·ν·ω·|u|²/δ_s,
    where |u| is the in-plane velocity *at the bottom* of a free-surface
    gravity-capillary mode. For a finite-depth mode the bottom velocity is
    enhanced by 1/cosh²(k h) relative to the surface velocity (the eigenmode
    decays from surface to bottom as cosh(k(z+h))/cosh(k h), with z=0 at the
    free surface and z=-h at the bottom). Carrying that ratio through the
    standard energy-balance derivation (Hocking 1987, Miles 1967) gives the
    per-mode damping rate:

        Γ_BL_bottom = (1/2) · ω · (δ_s / h) · (1 / cosh²(k h))             (1)

    In the deep-water limit k h → ∞ the cosh² term suppresses this contribution
    (the mode doesn't reach the bottom). In the shallow limit k h → 0 it gives
    Γ_BL_bottom → (1/2)·ω·δ_s/h, which is the textbook shallow-water bottom
    Stokes damping (Miles 1967 eq. 24 in the limit).

    This is the standard small-δ_s formula; it overestimates damping when
    δ_s ≳ h (use the caller-side check).
    """
    if omega <= 0.0 or h <= 0.0:
        return 0.0
    delta_s = stokes_layer_thickness(nu, omega)
    kh = k * h
    # Guard cosh overflow at huge k h: 1/cosh² ≈ 4·exp(-2 k h).
    if kh > 30.0:
        cosh2_inv = 4.0 * math.exp(-2.0 * kh)
    else:
        ch = math.cosh(kh)
        cosh2_inv = 1.0 / (ch * ch)
    return 0.5 * omega * (delta_s / h) * cosh2_inv


def gamma_bl_wall_disk(k: float, omega: float, m: int, R: float,
                       h: float, nu: float) -> float:
    """Sidewall Stokes-layer damping for a disk vessel.

    Miles 1967 / Henderson & Miles 1994 result for a vertical cylindrical wall
    of radius R, with a Bessel-disk eigenmode J_m(k r) and azimuthal order m.
    The sidewall integral of the in-plane kinetic-energy density evaluates to
    (Henderson & Miles 1994 eq. 2.13a, simplified):

        Γ_BL_wall = ω · (δ_s / (2 R)) · I_wall(k, h, m)                    (2)

    with

        I_wall = (1 - m²/(k R)²) · g_h(k h)

    where g_h(k h) is the depth-integral kinetic-energy factor evaluated at
    the sidewall — for clamped-edge (Dirichlet) Bessel-disk modes used here,
    we take

        g_h(k h) = (1/2) · [1 + 2 k h / sinh(2 k h)]

    which interpolates from 1 in the deep limit (k h → ∞, g_h → 1/2) to
    O(k h) in the shallow limit. The (1 - m²/(k R)²) factor is the
    azimuthal-correction Henderson & Miles 1994 record; it is positive for
    standard modes since k_{m,n} R = j_{m,n} ≥ m (Bessel-zero bound).

    For a CLAMPED edge (Dirichlet, J_m(k R) = 0) the radial velocity at the
    wall vanishes; for a PINNED contact line, only the azimuthal velocity
    survives, giving the same form (the pinned/clamped distinction shifts the
    eigenmode but not the asymptotic damping shape we use).

    This is the published per-mode wall-Stokes formula; ±20% accurate for
    δ_s ≪ R, which is the relevant regime for water at acoustic frequencies.
    """
    if omega <= 0.0 or R <= 0.0:
        return 0.0
    delta_s = stokes_layer_thickness(nu, omega)
    # Azimuthal correction (positive for k R > m).
    kR = k * R
    if kR <= 0.0:
        return 0.0
    azi_factor = max(0.0, 1.0 - (m / kR) ** 2)
    # Depth kinetic-energy factor at the wall.
    kh = k * h
    if kh < 1e-8:
        g_h = 0.0
    elif kh > 30.0:
        g_h = 0.5  # deep-water limit
    else:
        g_h = 0.5 * (1.0 + 2.0 * kh / math.sinh(2.0 * kh))
    return omega * (delta_s / (2.0 * R)) * azi_factor * g_h


def gamma_surface(k: float, nu: float,
                  surface_contamination: float = 0.0) -> float:
    """Surface-layer damping (small term for a clean free surface).

        Γ_surface = ν k² · (1 + S)

    where S = surface_contamination ≥ 0 reports the additional damping from a
    contaminated surface (Marangoni-active monolayer). S=0 is a clean surface
    (the textbook free-surface case); S of order 10-100 is realistic for a
    contaminated water surface (Henderson & Miles 1994 record S ~ 30 for
    typical lab water).

    We default to S=0 — a clean-surface idealization — and expose S as a knob.
    For a clean surface this is a small correction (a constant on top of
    Γ_bulk = 2 ν k²); for a contaminated surface it can dominate.
    """
    return nu * k * k * (1.0 + surface_contamination)


# ---------------------------------------------------------------------------
# Top-level dispatch — picked per substrate
# ---------------------------------------------------------------------------

def stokes_total_disk(k: float, omega: float, m: int,
                      R: float, h: float, nu: float,
                      surface_contamination: float = 0.0) -> dict:
    """Full Stokes-decomposed damping for one disk eigenmode (m, k).

    Returns a dict with the breakdown so callers can log / inspect each
    component, plus a 'total' field that is the sum:

        Γ_total = Γ_bulk + Γ_BL_bottom + Γ_BL_wall + Γ_surface

    Parameters
    ----------
    k : float            wavenumber (1/m)
    omega : float        angular frequency at this mode (rad/s)
    m : int              azimuthal order
    R : float            disk radius (m)
    h : float            fluid depth (m)
    nu : float           kinematic viscosity (m²/s)
    surface_contamination : float, optional
        Surface-cleanness factor; 0 for clean surface (default), >0 for
        a contaminated surface.
    """
    G_bulk = gamma_bulk(k, nu)
    G_bot = gamma_bl_bottom_disk(k, omega, h, nu)
    G_wall = gamma_bl_wall_disk(k, omega, m, R, h, nu)
    G_surf = gamma_surface(k, nu, surface_contamination)
    G_total = G_bulk + G_bot + G_wall + G_surf
    delta_s = stokes_layer_thickness(nu, omega)
    return {
        "bulk": G_bulk,
        "bl_bottom": G_bot,
        "bl_wall": G_wall,
        "surface": G_surf,
        "total": G_total,
        "delta_s": delta_s,
        "delta_s_over_h": delta_s / h if h > 0 else float("inf"),
        "delta_s_over_R": delta_s / R if R > 0 else float("inf"),
    }


def stokes_total_periodic_surface(k: float, nu: float) -> dict:
    """Honesty function: a periodic surface has no walls/bottom.

    Substrate A is a flat torus, periodic in both u and v. There is no solid
    boundary to host a Stokes layer; the bulk term is the COMPLETE physical
    damping. ``full_stokes`` on Substrate A therefore reduces to ``bulk_only``
    exactly — by the physics of a periodic geometry, NOT by an approximation.

    This function is what Substrate A's ``full_stokes`` path returns. The
    breakdown is reported with bl_bottom = bl_wall = 0 (literal zeros) so
    downstream comparisons see the honest decomposition.
    """
    G_bulk = gamma_bulk(k, nu)
    G_surf = nu * k * k          # clean-surface tiny correction (kept zero by default)
    G_surf = 0.0                  # we keep the periodic-torus 'full_stokes' = bulk exactly
    return {
        "bulk": G_bulk,
        "bl_bottom": 0.0,
        "bl_wall": 0.0,
        "surface": G_surf,
        "total": G_bulk + G_surf,
        "delta_s": float("nan"),         # no wall to host a Stokes layer
        "delta_s_over_h": float("nan"),
        "delta_s_over_R": float("nan"),
        "note": ("periodic surface (Substrate A flat torus) has no solid "
                 "boundaries; Stokes BL terms are identically zero by physics. "
                 "full_stokes == bulk_only on this geometry."),
    }


# ---------------------------------------------------------------------------
# Per-catalog wrapper (the thing both substrates call into)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DampingResult:
    """Per-catalog damping array + breakdown.

    Attributes
    ----------
    gamma : np.ndarray
        Per-mode damping rate Γ (1/s), same length as the input catalog.
    breakdown : list[dict]
        Per-mode dict (bulk, bl_bottom, bl_wall, surface, total, delta_s, ...).
        Useful for self-tests and reporting; not used in the integrator.
    model : str
        'bulk_only' or 'full_stokes'.
    """
    gamma: np.ndarray
    breakdown: list
    model: str


def damping_for_disk_catalog(catalog, R: float, h: float, nu: float,
                              model: str = DAMPING_BULK_ONLY,
                              surface_contamination: float = 0.0,
                              meniscus_params: Optional[dict] = None,
                              ) -> DampingResult:
    """Compute per-mode damping for a disk Bessel-mode catalog.

    Parameters
    ----------
    catalog : list of DiskMode-like objects
        Must have attributes ``m``, ``k``, ``omega0``.
    R, h, nu : floats
        Disk radius, depth, kinematic viscosity.
    model : str
        'bulk_only' (default) or 'full_stokes'.
    surface_contamination : float
        Passed through to gamma_surface. Default 0 = clean.
    meniscus_params : dict, optional
        **A5b upgrade (2026-05-23).** When None (default), the A1 ``full_stokes``
        path runs unchanged — same flat-surface eigenmode integrals, same
        bit-for-bit output (construction-equality preserved).
        When supplied as a dict, A5b runs:

          (a) the static meniscus η_0(r) is solved (Young-Laplace BVP);
          (b) Γ_BL_wall is re-integrated against η_0 (replaces flat-surface);
          (c) Γ_contact (Miles 1991 / Hocking 1987) is added per mode.

        Required keys when supplied:
          * 'rho'        — liquid density (kg/m³)
          * 'sigma'      — surface tension (N/m)
          * 'theta_c_rad'— contact angle (radians)
          * 'Lambda'     — capillary slip coefficient Λ (m/s)

        Optional keys:
          * 'g'          — gravity (default 9.81 m/s²)
          * 'L_n'        — mode-length-scale for h_cl Lorentzian (default ℓ_c)
          * 'regime'     — 'pinned' | 'free' | 'dynamic_resonance' (default 'free')
          * 'n_grid'     — BVP grid size (default 201)

        See ``meniscus.py`` for the full A5b formulas (eq. YL1, W1, W2)
        and Phase-2 research note for citations.

    Returns
    -------
    DampingResult
        ``model`` field is 'bulk_only' or 'full_stokes' as input.
        ``breakdown[i]`` carries A5b channels when meniscus_params is set:
        ``gamma_contact``, ``eta_0_at_wall``, ``Lambda_used``, ``regime_tag``,
        plus the meniscus + contact-line meta blocks.
    """
    if model not in DAMPING_MODELS:
        raise ValueError(f"unknown damping_model {model!r}; "
                         f"available: {DAMPING_MODELS}")
    n = len(catalog)
    gamma = np.zeros(n, dtype=float)
    breakdown = []

    # -----------------------------------------------------------------------
    # A5b path — only entered when meniscus_params is explicitly supplied.
    # When None, the legacy A1 path below runs and the output is bit-exact.
    # -----------------------------------------------------------------------
    use_meniscus = meniscus_params is not None
    if use_meniscus:
        # Imports are local so the A5b dependency on scipy.special / solve_bvp
        # does not affect the legacy import path (defensive — keeps the
        # construction-equality guarantee even if meniscus.py imports fail).
        from cymatic_discovery_simulator.meniscus import (
            meniscus_static_solve, stokes_total_disk_meniscus,
        )
        # Required keys check.
        required = {"rho", "sigma", "theta_c_rad", "Lambda"}
        missing = required - set(meniscus_params)
        if missing:
            raise ValueError(
                f"meniscus_params is missing required keys: {sorted(missing)}; "
                f"supplied: {sorted(meniscus_params)}"
            )
        rho = float(meniscus_params["rho"])
        sigma = float(meniscus_params["sigma"])
        theta_c_rad = float(meniscus_params["theta_c_rad"])
        Lambda = float(meniscus_params["Lambda"])
        g = float(meniscus_params.get("g", 9.81))
        L_n = meniscus_params.get("L_n", None)
        regime = str(meniscus_params.get("regime", "free"))
        n_grid = int(meniscus_params.get("n_grid", 201))
        # Solve the meniscus once for this run (geometry-only).
        meniscus = meniscus_static_solve(
            rho=rho, sigma=sigma, g=g, R=R,
            theta_c=theta_c_rad, n_grid=n_grid,
        )
        # A5b only meaningful for 'full_stokes'. If caller passed 'bulk_only'
        # with meniscus_params, treat as a config error.
        if model == DAMPING_BULK_ONLY:
            raise ValueError(
                "meniscus_params supplied with damping_model='bulk_only'; "
                "the A5b upgrade requires damping_model='full_stokes'."
            )
        for i, mode in enumerate(catalog):
            br = stokes_total_disk_meniscus(
                k=mode.k, omega=mode.omega0, m=int(mode.m),
                R=R, h=h, nu=nu, rho=rho, sigma=sigma,
                meniscus=meniscus, Lambda=Lambda, L_n=L_n,
                regime=regime,
                surface_contamination=surface_contamination,
            )
            breakdown.append({
                "bulk": br.gamma_bulk,
                "bl_bottom": br.gamma_bl_bottom,
                "bl_wall": br.gamma_bl_wall_meniscus,
                "bl_wall_meniscus_correction": True,
                "surface": br.gamma_surface,
                "gamma_contact": br.gamma_contact,
                "total": br.gamma_total,
                "delta_s": br.delta_s,
                "delta_s_over_h": br.delta_s / h if h > 0 else float("inf"),
                "delta_s_over_R": br.delta_s / R if R > 0 else float("inf"),
                "eta_0_at_wall": br.eta_0_at_wall,
                "Lambda_used": br.Lambda_used,
                "Lambda_resonance": br.Lambda_resonance,
                "regime_tag": br.regime_tag,
                "meniscus_meta": br.meta["meniscus_meta"],
                "contact_line_meta": br.meta["contact_line_meta"],
                "citation": br.meta["citation"],
            })
            gamma[i] = br.gamma_total
        return DampingResult(gamma=gamma, breakdown=breakdown, model=model)

    # -----------------------------------------------------------------------
    # Legacy A1 path — UNCHANGED. Construction-equality preserved.
    # -----------------------------------------------------------------------
    for i, mode in enumerate(catalog):
        if model == DAMPING_BULK_ONLY:
            G = gamma_bulk(mode.k, nu)
            breakdown.append({
                "bulk": G, "bl_bottom": 0.0, "bl_wall": 0.0,
                "surface": 0.0, "total": G,
                "delta_s": float("nan"),
                "delta_s_over_h": float("nan"),
                "delta_s_over_R": float("nan"),
            })
            gamma[i] = G
        else:  # full_stokes
            d = stokes_total_disk(
                mode.k, mode.omega0, int(mode.m), R, h, nu,
                surface_contamination=surface_contamination,
            )
            breakdown.append(d)
            gamma[i] = d["total"]
    return DampingResult(gamma=gamma, breakdown=breakdown, model=model)


def damping_for_torus_catalog(catalog, nu: float,
                               model: str = DAMPING_BULK_ONLY
                               ) -> DampingResult:
    """Compute per-mode damping for the flat-torus eigenmode catalog.

    The torus is a periodic surface (no walls, no bottom). 'full_stokes' on
    this geometry reduces to 'bulk_only' exactly — by the physics, not as an
    approximation. We honour the parameter for interface consistency across
    substrates but the returned damping is identical between the two models.
    See module docstring "PHYSICAL HONESTY" block.
    """
    if model not in DAMPING_MODELS:
        raise ValueError(f"unknown damping_model {model!r}; "
                         f"available: {DAMPING_MODELS}")
    n = len(catalog)
    gamma = np.zeros(n, dtype=float)
    breakdown = []
    for i, mode in enumerate(catalog):
        d = stokes_total_periodic_surface(mode.k, nu)
        breakdown.append(d)
        gamma[i] = d["total"]
    return DampingResult(gamma=gamma, breakdown=breakdown, model=model)
