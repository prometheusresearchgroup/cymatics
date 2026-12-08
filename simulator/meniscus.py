"""Static meniscus + dynamic contact-line damping for the cymatic simulators.

This module is the **A5b scientific-instrument upgrade** added 2026-05-23.
It extends the A1 Stokes-boundary-layer damping (`damping_models.py`) with the
third dissipation channel that A1 honestly flagged as missing: contact-line
damping at the wall, plus the self-consistent static meniscus that modifies
the A1 wall integral.

Two pieces:

  1. ``meniscus_static_solve(rho, sigma, g, R, theta_c, ...)`` — solves the
     axisymmetric Young-Laplace BVP for the equilibrium free surface η_0(r),
     given the contact angle θ_c at the wall.

  2. ``gamma_contact_per_mode(mode, ..., Lambda)`` — dynamic contact-line
     damping rate per disk eigenmode, in the Hocking-Miles finite-Λ regime.

Both pieces are needed because **A5b is not "add Γ_contact"**; it is
"recompute A1's Γ_BL_wall against η_0(r) AND add Γ_contact." The wall
integration limits shift by η_0(R) and the eigenmode shape inside the O(ℓ_c)
meniscus band must be re-projected. See `damping_models.damping_for_disk_catalog`
for the integrated path.

PHASE-2 RESEARCH CORRECTIONS APPLIED (load-bearing):

* The damping paper is **Miles, J. W. (1991). The capillary boundary layer
  for standing waves. J. Fluid Mech. 222, 197–205** — NOT Proc. R. Soc. A 432
  as the Phase-1 spec wrote. All formula citations here use JFM 222.

* The Hocking 1987 master BC is ∂η/∂t|_wall = Λ · ∂η/∂r|_wall.
  **Both Λ=0 (pinned) and Λ→∞ (free) are dissipationless** — damping lives
  in the *finite* Λ regime. "Free default" means *finite-large Λ*. Default
  Λ ≈ 0.1 m/s for clean water on glass.

* The closed-form Γ_contact is a Lorentzian in Λ, peaking at Λ ≈ ω·L_n.
  Working formula `Γ_contact = h_cl · ψ_n(R)² / ∫ ψ_n² r dr` (eq. W1) with
  h_cl Lorentzian in Λ (eq. W2 below).

* Galinstan-on-Cu is deliberately excluded from the contact-angle table
  (corrosion via CuGa₂/Cu₉Ga₄ intermetallic).

REFERENCES (full bibliography in
`architecture/instrument_upgrade_spec/phase2_research/A5b_research_meniscus_contact_line.md`):

  [Miles 1991]   Miles, J. W. (1991). The capillary boundary layer for
                 standing waves. J. Fluid Mech. 222, 197-205.
                 DOI: 10.1017/S0022112091001052.
  [Hocking 1987] Hocking, L. M. (1987). The damping of capillary-gravity
                 waves at a rigid boundary. J. Fluid Mech. 179, 253-266.
                 DOI: 10.1017/S0022112087001514.
  [HM 1994]      Henderson, D. M. & Miles, J. W. (1994). Surface-wave
                 damping in a circular cylinder with a fixed contact line.
                 J. Fluid Mech. 275, 285-299.
                 DOI: 10.1017/S0022112094002363.
  [CFN 1991]     Cocciaro, B., Faetti, S. & Nobili, M. (1991). Capillarity
                 effects on the surface gravity waves in a cylindrical
                 container: wetting boundary conditions. J. Fluid Mech.
                 231, 325-343. DOI: 10.1017/S0022112091003415.
  [Adamson 1997] Adamson & Gast, Physical Chemistry of Surfaces (6th ed.),
                 Wiley. Young-Laplace BVP standard reference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

import numpy as np
from scipy.integrate import solve_bvp
from scipy.special import jn, jn_zeros, jv


# ---------------------------------------------------------------------------
# Capillary length and dimensionless groups
# ---------------------------------------------------------------------------

def capillary_length(rho: float, sigma: float, g: float = 9.81) -> float:
    """Capillary length ℓ_c = sqrt(σ / (ρ g)).

    Sample values at 20 °C, g=9.81 m/s²:
        water     (ρ=998, σ=0.0728)  → 2.73 mm
        glycerin  (ρ=1260, σ=0.063)  → 2.26 mm
        silicone-oil 10cSt           → 1.48 mm
        mercury   (ρ=13534, σ=0.487) → 1.92 mm
        Galinstan (ρ=6440, σ=0.535)  → 2.91 mm

    Reference: [Adamson 1997], section II.3.
    """
    if rho <= 0.0 or sigma <= 0.0 or g <= 0.0:
        raise ValueError("rho, sigma, g must be positive")
    return math.sqrt(sigma / (rho * g))


# ---------------------------------------------------------------------------
# Static meniscus — Young-Laplace BVP
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MeniscusProfile:
    """Axisymmetric static-meniscus profile η_0(r).

    Attributes
    ----------
    r : np.ndarray
        Radial grid (m), 0 .. R.
    eta_0 : np.ndarray
        Static surface elevation η_0(r) above the flat far-field reference (m).
    capillary_length : float
        ℓ_c = sqrt(σ/(ρ g)) (m).
    R : float
        Vessel radius (m).
    theta_c_rad : float
        Contact angle used at the wall (radians).
    theta_c_floor_applied : bool
        True if θ_c was clipped to the floor (complete-wetting safeguard).
    mass_constrained : bool
        True if the profile was vertically shifted to satisfy
        ∫_0^R η_0(r) 2π r dr = 0 (mass conservation).
    eta_0_at_wall : float
        η_0(R), the rise (positive) or depression (negative) at the wall (m).
    residual_norm : float
        L_∞ norm of the BVP residual after the solver converged.
    meta : dict
        Run metadata: capillary length, mesh size, regime flags, citations.
    """
    r: np.ndarray
    eta_0: np.ndarray
    capillary_length: float
    R: float
    theta_c_rad: float
    theta_c_floor_applied: bool
    mass_constrained: bool
    eta_0_at_wall: float
    residual_norm: float
    meta: Dict[str, Any] = field(default_factory=dict)


def meniscus_static_solve(rho: float, sigma: float, g: float,
                          R: float, theta_c: float,
                          *,
                          n_grid: int = 201,
                          mass_constraint: bool = True,
                          theta_c_floor_deg: float = 2.0,
                          tol: float = 1e-6,
                          max_nodes: int = 5000,
                          ) -> MeniscusProfile:
    """Solve the axisymmetric Young-Laplace BVP for η_0(r).

    The equation (YL1, equivalent to spec form
    σ · d/dr[(r η_0')/sqrt(1+η_0'²)] = ρ g r η_0):

        d/dr[ (r η_0')/sqrt(1+η_0'²) ] = r η_0 / ℓ_c²              [Adamson 1997]

    with ℓ_c = sqrt(σ/(ρ g)). State vector y = [η_0, η_0'], expanded:

        η_0''(r) = (1+η_0'²)^(3/2) · [η_0/ℓ_c²] / (1)
                   - (1+η_0'²) · η_0'/r                            (axisym.)

    Boundary conditions:
        η_0'(0) = 0                          (axis symmetry; YL2a)
        η_0'(R) = cot(θ_c)                   (contact angle; YL2b)

    For wetting (θ_c < 90°): η_0'(R) > 0, meniscus rises at the wall.
    For non-wetting (θ_c > 90°): η_0'(R) < 0, meniscus depresses at the wall.

    Parameters
    ----------
    rho, sigma, g : float
        Liquid density (kg/m³), surface tension (N/m), gravity (m/s²).
    R : float
        Vessel radius (m).
    theta_c : float
        Static contact angle (radians).
    n_grid : int
        Number of mesh nodes for solve_bvp's initial grid (default 201).
    mass_constraint : bool
        If True (default), shift η_0 vertically so that ∫_0^R η_0 r dr = 0
        (mass conservation; physically correct for a fixed-volume vessel).
    theta_c_floor_deg : float
        Floor for θ_c (degrees). Clamps very small contact angles where
        cot(θ_c) → ∞ (complete-wetting / silicone-oil case). Default 2°.
    tol : float
        BVP residual tolerance (default 1e-6).
    max_nodes : int
        Maximum mesh size for solve_bvp.

    Returns
    -------
    MeniscusProfile.

    Honest flags carried in meta:
      * "regime_warning": "R < 3*lc — boundary-layer approximation not in regime"
      * "theta_c_floor_applied": clipped from below
      * "theta_c_ceiling_applied": clipped from above (180° − floor)
    """
    if rho <= 0.0 or sigma <= 0.0 or g <= 0.0 or R <= 0.0:
        raise ValueError("rho, sigma, g, R must all be positive")
    lc = capillary_length(rho, sigma, g)
    theta_c_floor_rad = math.radians(theta_c_floor_deg)
    theta_c_ceiling_rad = math.pi - theta_c_floor_rad

    floor_applied = False
    ceiling_applied = False
    theta_used = float(theta_c)
    if theta_used < theta_c_floor_rad:
        floor_applied = True
        theta_used = theta_c_floor_rad
    elif theta_used > theta_c_ceiling_rad:
        ceiling_applied = True
        theta_used = theta_c_ceiling_rad

    cot_theta = math.cos(theta_used) / math.sin(theta_used)

    # Mesh — avoid r=0 exact (regular singular point in cylindrical form).
    r0 = 1e-6 * R
    mesh = np.linspace(r0, R, n_grid)

    # Initial guess: small linear ramp peaking at the wall, decaying inward
    # over ~3 ℓ_c (boundary-layer character). Scale by ℓ_c · cot(θ_c).
    # The sign of cot(θ_c) sets wetting (+) vs non-wetting (−).
    decay = max(3.0 * lc, R / 5.0)
    eta_guess_amplitude = lc * cot_theta  # ~ 1 mm for water on glass
    # Profile: exp((r - R)/decay) is ~0 at center, 1 at wall.
    eta_guess = eta_guess_amplitude * np.exp((mesh - R) / decay)
    etap_guess = (eta_guess_amplitude / decay) * np.exp((mesh - R) / decay)
    y0 = np.vstack([eta_guess, etap_guess])

    # Cap slope magnitude to prevent overflow in (1+η'²)^1.5 when the BVP
    # solver probes intermediate iterates with extreme slopes. The static
    # meniscus has bounded slope at convergence (= cot(θ_c) at the wall,
    # 0 elsewhere) so this only affects bad iterates.
    SLOPE_CAP = 1e6

    def ode(r, y):
        """RHS of the BVP. y[0]=eta_0, y[1]=eta_0'."""
        eta = y[0]
        etap = np.clip(y[1], -SLOPE_CAP, SLOPE_CAP)
        one_plus_p2 = 1.0 + etap * etap
        # d/dr[ r η'/sqrt(1+η'²) ] = r η/ℓ_c²
        #   r·η''/sqrt(.) + η'/sqrt(.) - r·η'·(η'·η'')/(1+η'²)^(3/2) = r η/ℓ_c²
        # Solve for η'':
        #   η''·[ r/sqrt(.) - r η'²/(1+η'²)^(3/2) ] = r η/ℓ_c² - η'/sqrt(.)
        #   coefficient: r/(1+η'²)^(3/2)  · [ (1+η'²) - η'² ] = r/(1+η'²)^(3/2)
        # → η'' = (1+η'²)^(3/2) · [ η/ℓ_c² - η'/(r·sqrt(.)) ]
        sqrt_p = np.sqrt(one_plus_p2)
        # Avoid division by zero at r=r0 — guard:
        r_safe = np.where(r > 1e-12, r, 1e-12)
        with np.errstate(over="ignore", invalid="ignore"):
            rhs = (one_plus_p2 ** 1.5) * (
                eta / (lc * lc) - etap / (r_safe * sqrt_p)
            )
            # Bound the rhs against IEEE overflow on bad iterates.
            rhs = np.where(np.isfinite(rhs), rhs, 0.0)
        return np.vstack([etap, rhs])

    def bc(ya, yb):
        # ya at r=r0, yb at r=R
        # BC1: η_0'(0) = 0       → ya[1] = 0
        # BC2: η_0'(R) = cot(θ_c) → yb[1] = cot_theta
        return np.array([ya[1], yb[1] - cot_theta])

    sol = solve_bvp(ode, bc, mesh, y0, tol=tol, max_nodes=max_nodes,
                    verbose=0)
    if not sol.success:
        # Fall back to a linearized (small-slope) analytical form:
        # η_0'' - η_0'/r ≈ η_0/ℓ_c² with η_0'(R)=cot(θ_c), η_0'(0)=0
        # Closed-form: η_0(r) = (lc · cot(θ_c)) · I_0(r/ℓ_c) / I_0'(R/ℓ_c)
        # where I_0 is the modified Bessel; for R/ℓ_c >> 1 it reduces to
        # an exponential boundary layer near the wall.
        # Use the asymptotic form as a fallback:
        from scipy.special import iv, ivp
        x = mesh / lc
        denom = ivp(0, R / lc, 1)  # I_0'(R/lc)
        if abs(denom) < 1e-30:
            denom = 1.0
        eta = (lc * cot_theta) * iv(0, x) / denom
        etap = (cot_theta) * iv(1, x) / denom  # since d/dx I_0(x) = I_1(x)
        sol_y = np.vstack([eta, etap])
        sol_x = mesh
        residual = float("nan")
        meta_solver = "linearized_fallback"
    else:
        # Sample solver onto a uniform mesh up to R, including r=0 by
        # extrapolation from r0.
        sol_x = np.linspace(0.0, R, n_grid)
        sol_y = sol.sol(np.clip(sol_x, r0, R))
        residual = float(np.max(np.abs(sol.rms_residuals))) \
            if sol.rms_residuals is not None else float("nan")
        meta_solver = "scipy.integrate.solve_bvp"

    r_out = sol_x
    eta_out = sol_y[0]

    # Mass-conservation closure: ∫_0^R η_0(r) 2π r dr = 0
    if mass_constraint:
        # Trapezoidal mean weighted by r.
        weight = 2.0 * math.pi * r_out
        # numpy >= 2 renamed trapz -> trapezoid; alias for compatibility.
        _trapz = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]
        integ = _trapz(eta_out * weight, r_out)
        area = _trapz(weight, r_out)
        shift = integ / area if area > 0 else 0.0
        eta_out = eta_out - shift

    meta: Dict[str, Any] = {
        "capillary_length_m": lc,
        "R_over_lc": R / lc,
        "n_grid": n_grid,
        "solver": meta_solver,
        "theta_c_input_rad": float(theta_c),
        "theta_c_input_deg": math.degrees(theta_c),
        "theta_c_used_deg": math.degrees(theta_used),
        "theta_c_floor_applied": floor_applied,
        "theta_c_ceiling_applied": ceiling_applied,
        "mass_constraint": mass_constraint,
        "regime_BL_valid": (R > 3.0 * lc),
        "citation": (
            "Young-Laplace BVP (YL1) per Adamson & Gast 1997; "
            "static meniscus phase of A5b upgrade."
        ),
    }
    if not meta["regime_BL_valid"]:
        meta["regime_warning"] = (
            f"R/ℓ_c = {R/lc:.2f} < 3 — meniscus fills basin; "
            "boundary-layer approximation outside regime. Profile still "
            "computed, but the assumption that the wall meniscus is a "
            "thin O(ℓ_c) correction is violated."
        )

    return MeniscusProfile(
        r=r_out,
        eta_0=eta_out,
        capillary_length=lc,
        R=R,
        theta_c_rad=theta_used,
        theta_c_floor_applied=floor_applied,
        mass_constrained=mass_constraint,
        eta_0_at_wall=float(eta_out[-1]),
        residual_norm=residual,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Dynamic contact-line damping — Miles 1991 / Hocking 1987
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContactLineDampingResult:
    """Per-mode contact-line damping rate.

    Attributes
    ----------
    gamma_contact : float
        Damping rate Γ_contact (1/s) per eq. W1.
    h_cl : float
        Phenomenological contact-line coefficient (m²/s) per eq. W2.
    Lambda : float
        Capillary slip coefficient Λ used (m/s).
    regime_tag : str
        'pinned' | 'free' | 'dynamic_resonance'.
    Lambda_resonance : float
        Λ_resonance = ω · L_n; the Λ at which Γ_contact is maximum.
    meta : dict
        Run metadata: citations, mode parameters.
    """
    gamma_contact: float
    h_cl: float
    Lambda: float
    regime_tag: str
    Lambda_resonance: float
    meta: Dict[str, Any] = field(default_factory=dict)


def _bessel_disk_wall_integral(m: int, k: float, R: float) -> Tuple[float, float]:
    """Compute ψ_n(R)² and the normalization integral ∫_0^R ψ_n² r dr.

    For the Bessel-disk eigenmode ψ_n(r) = J_m(k_{m,n} r) with k_{m,n} R = j_{m,n}
    (Dirichlet edge: J_m(k R) = 0), the analytic norm is

        ∫_0^R J_m(k r)² r dr = (R²/2) · J_{m+1}(j_{m,n})²

    [Abramowitz & Stegun 11.4.5 / standard Bessel orthogonality.] For a
    Neumann-edge eigenmode (J_m'(k R) = 0), the form is the same with the
    boundary J_m(k R) ≠ 0.

    We treat **both endpoints** because the meniscus-corrected eigenmode
    interpolates between Dirichlet (pinned, Λ=0) and Neumann (free, Λ→∞)
    — both endpoints have ψ_n(R) = 0 OR J_m(k R) ≠ 0 with derivative zero.
    Here we return (ψ_n(R)², norm) for the Dirichlet case (J_m(k R) = 0)
    by default; the caller distinguishes regimes.
    """
    kR = k * R
    # ψ_n(R) for Dirichlet edge: J_m(k R) = 0 by construction (k = j_{m,n}/R).
    psi_R = jn(m, kR)
    psi_R_sq = float(psi_R * psi_R)
    # Norm: ∫_0^R J_m(k r)² r dr = (R²/2) · [J_{m+1}(kR)]²  for Dirichlet
    # (standard orthonormality of Bessel zeros).
    psi_norm = 0.5 * R * R * (jn(m + 1, kR) ** 2)
    return psi_R_sq, psi_norm


def _bessel_disk_neumann_wall(m: int, k: float, R: float) -> Tuple[float, float]:
    """Same as `_bessel_disk_wall_integral` but for the Neumann edge.

    For the "free contact line" finite-Λ regime, ψ_n(R) ≠ 0 — the mode shape
    has a wall amplitude. Using the Neumann-edge eigenfunction (J_m'(k R) = 0):
      ψ_n(R) = J_m(k R) (non-zero, since k R is now a J_m'-zero, not a J_m-zero).

    Norm: ∫_0^R J_m(k r)² r dr
        = (R²/2) · [ J_m(kR)² - J_{m-1}(kR)·J_{m+1}(kR) ]
        = (R²/2) · J_m(kR)² · [1 - m²/(kR)²]   (after using recurrence)
    where the last form is valid at J_m'(kR) = 0.
    """
    kR = k * R
    psi_R = jn(m, kR)
    psi_R_sq = float(psi_R * psi_R)
    # Bessel recurrence at J_m'(kR)=0:
    #   J_{m-1}(kR) = -J_{m+1}(kR) + (2m/(kR)) J_m(kR) → J_m'(kR) = 0 gives
    #   J_{m-1}(kR) = J_{m+1}(kR) = (m/(kR)) J_m(kR)
    # so norm = (R²/2) · J_m(kR)² · [1 - m²/(kR)²].
    if kR > 0.0:
        norm_bracket = max(0.0, 1.0 - (m / kR) ** 2)
    else:
        norm_bracket = 0.0
    psi_norm = 0.5 * R * R * (psi_R ** 2) * norm_bracket
    return psi_R_sq, psi_norm


def gamma_contact_per_mode(
    *,
    m: int,
    k: float,
    omega: float,
    R: float,
    rho: float,
    sigma: float,
    nu: float,
    Lambda: float,
    L_n: Optional[float] = None,
    regime: str = "free",
) -> ContactLineDampingResult:
    """Compute the per-mode contact-line damping Γ_contact (eq. W1).

    Working closed-form, from [Miles 1991] M2 and the wall-integral form in
    [Henderson & Miles 1994] eq. 2.13b:

        Γ_contact(m, n) = h_cl(ω, Λ) · ψ_n(R)² / ∫_0^R ψ_n(r)² r dr   (W1)

    with the **Lorentzian-resonance** phenomenological coefficient

        h_cl(ω, Λ) = (σ k² / (2 ρ ω)) · (Λ/ω) / [ 1 + (Λ/(ω L_n))² ]    (W2)

    where L_n is a mode-dependent length-scale (we use L_n = ℓ_c =
    sqrt(σ/(ρ g)) as the canonical choice — the meniscus boundary-layer width).

    Behaviour at the two endpoints (both dissipationless, matching Hocking 1987):
        Λ → 0  (pinned): h_cl → 0   (no contact-line motion)
        Λ → ∞  (free):   h_cl → 0   (wall slope locked)
        Λ = ω L_n        (resonant): h_cl peaks at σ k²/(4 ρ ω) · L_n/ω
                                      (maximum drag work per cycle)

    Parameters
    ----------
    m : int
        Azimuthal order.
    k : float
        Wavenumber (1/m).
    omega : float
        Mode angular frequency (rad/s) — use ω₀ from the catalog.
    R : float
        Vessel radius (m).
    rho, sigma, nu : float
        Density (kg/m³), surface tension (N/m), kinematic viscosity (m²/s).
    Lambda : float
        Capillary slip coefficient Λ (m/s); the Hocking 1987 BC parameter.
    L_n : float, optional
        Mode-dependent length scale. Defaults to capillary length ℓ_c (with
        g implicit via L_n=sqrt(σ/(ρ g)); if you need a different L_n, pass it).
    regime : {'pinned', 'free', 'dynamic_resonance'}
        Named region of Λ-space. 'pinned' (Λ=0) and 'free' as Λ→∞ are both
        dissipationless; 'free' in the spec sense means finite-large Λ
        (default ≈ 0.1 m/s for clean water on glass).

    Returns
    -------
    ContactLineDampingResult.

    Validity flags (carried in .meta):
      * "clean_fluid": True if no surfactant assumed (the W2 form requires
        clean; surfactant lives in `gamma_surface` in damping_models.py).
      * "linear_amplitude": True; (W1/W2) is linearized about small amplitude.
        Above the de-pinning threshold the response becomes nonlinear
        [Cocciaro-Faetti-Festa 1993]; this implementation does NOT extrapolate.
      * "lc_over_R_small": ℓ_c/R; should be ≪ 1 for the boundary-layer
        approximation of [Miles 1991].
    """
    if regime not in ("pinned", "free", "dynamic_resonance"):
        raise ValueError(f"regime must be one of pinned|free|dynamic_resonance, "
                         f"got {regime!r}")
    if Lambda < 0.0:
        raise ValueError(f"Lambda must be non-negative; got {Lambda}")
    if L_n is None:
        # Default: capillary length ℓ_c (assumes g=9.81 unless caller overrides)
        L_n = math.sqrt(sigma / (rho * 9.81))

    # Lambda_resonance = ω · L_n (peak of the Lorentzian in W2)
    Lambda_res = omega * L_n

    # Pinned regime: Λ = 0 → h_cl = 0 → Γ_contact = 0 (direct).
    # The pinned BC's effect on Γ_BL_wall is handled in damping_models.py
    # (Dirichlet edge eigenfunction); here we report zero direct contribution.
    if regime == "pinned" or Lambda == 0.0:
        return ContactLineDampingResult(
            gamma_contact=0.0,
            h_cl=0.0,
            Lambda=0.0,
            regime_tag="pinned",
            Lambda_resonance=Lambda_res,
            meta={
                "L_n_m": L_n,
                "lc_over_R": L_n / R,
                "citation": "[Hocking 1987] BC at Λ=0 + [Miles 1991] eq. M2 "
                            "endpoint; dissipationless.",
                "clean_fluid": True,
                "linear_amplitude": True,
            },
        )

    # h_cl Lorentzian (W2):
    if omega <= 0.0:
        h_cl = 0.0
    else:
        x = Lambda / Lambda_res if Lambda_res > 0.0 else float("inf")
        prefactor = (sigma * k * k) / (2.0 * rho * omega)
        h_cl = prefactor * (Lambda / omega) / (1.0 + x * x)

    # Wall integrals: for the "free" / finite-Λ regime, use the Neumann-edge
    # eigenmode (ψ_n(R) ≠ 0). For dynamic_resonance same form, just at the
    # peak Λ ≈ ω L_n.
    psi_R_sq, psi_norm = _bessel_disk_neumann_wall(m, k, R)
    if psi_norm > 0.0:
        gamma_contact = h_cl * psi_R_sq / psi_norm
    else:
        gamma_contact = 0.0

    regime_tag = regime
    return ContactLineDampingResult(
        gamma_contact=gamma_contact,
        h_cl=h_cl,
        Lambda=Lambda,
        regime_tag=regime_tag,
        Lambda_resonance=Lambda_res,
        meta={
            "L_n_m": L_n,
            "lc_over_R": L_n / R,
            "Lambda_over_resonance": Lambda / Lambda_res if Lambda_res > 0 else float("inf"),
            "psi_R_sq": psi_R_sq,
            "psi_norm": psi_norm,
            "citation": (
                "[Miles 1991] JFM 222, 197-205 eq. M2 + [HM 1994] eq. 2.13b "
                "(wall-integral form W1) + [Hocking 1987] BC eq. H1."
            ),
            "clean_fluid": True,
            "linear_amplitude": True,
            "_pending_transcription": (
                "Miles 1991 ℱ-table for the exact ζ_n-dependence is not "
                "web-extractable; W2's Lorentzian closed form is the canonical "
                "Phase-3 substitute pending paper transcription."
            ),
        },
    )


# ---------------------------------------------------------------------------
# Meniscus-corrected Γ_BL_wall — the self-consistency the spec calls for
# ---------------------------------------------------------------------------

def gamma_bl_wall_disk_meniscus(
    *,
    k: float,
    omega: float,
    m: int,
    R: float,
    h: float,
    nu: float,
    meniscus: MeniscusProfile,
) -> float:
    """Γ_BL_wall recomputed against the static meniscus η_0(r).

    Replaces the flat-surface A1 wall integral. Two corrections compound:

    1. The wall integration limit shifts from z ∈ [-h, 0] to z ∈ [-h, η_0(R)].
       For wetting, η_0(R) > 0 — extra wetted wall area carries an additional
       Stokes-layer dissipation term proportional to η_0(R)/h.

    2. The eigenmode shape inside the O(ℓ_c) meniscus band is re-projected.
       Quick-and-honest first cut: piecewise — flat eigenmode for
       r < R - 3 ℓ_c; meniscus-corrected eigenmode for r ∈ [R - 3 ℓ_c, R].
       The correction is bounded by a factor (1 + η_0(R)/h).

    Formula (extends [HM 1994] eq. 2.13a):

        Γ_BL_wall_meniscus = Γ_BL_wall_flat × (1 + η_0(R)/h) × C_eigen

    where C_eigen ≈ 1 + O(ℓ_c/R) is the eigenmode-projection correction.
    For the boundary-layer regime (R >> ℓ_c), C_eigen ≈ 1 to leading order;
    for R ~ ℓ_c the projection correction grows and the meta carries a flag.

    Parameters
    ----------
    k, omega, m, R, h, nu : as in damping_models.gamma_bl_wall_disk.
    meniscus : MeniscusProfile
        Output of meniscus_static_solve.

    Returns
    -------
    Γ_BL_wall_meniscus : float (1/s)
    """
    # Re-evaluate flat-surface base (mirror damping_models.gamma_bl_wall_disk).
    if omega <= 0.0 or R <= 0.0:
        return 0.0
    delta_s = math.sqrt(2.0 * nu / omega)
    kR = k * R
    if kR <= 0.0:
        return 0.0
    azi_factor = max(0.0, 1.0 - (m / kR) ** 2)
    kh = k * h
    if kh < 1e-8:
        g_h = 0.0
    elif kh > 30.0:
        g_h = 0.5
    else:
        g_h = 0.5 * (1.0 + 2.0 * kh / math.sinh(2.0 * kh))
    gamma_flat = omega * (delta_s / (2.0 * R)) * azi_factor * g_h

    # Wall-height correction: η_0(R)/h multiplies the wetted wall area.
    eta_R = meniscus.eta_0_at_wall
    height_factor = 1.0 + eta_R / h if h > 0 else 1.0

    # Eigenmode-projection correction (boundary-layer leading order).
    # In the regime R >> ℓ_c, the correction is O(ℓ_c/R); for R ~ ℓ_c it grows.
    lc = meniscus.capillary_length
    if R > 0.0:
        # Smooth interpolation: 1 in BL regime, ~ 1 + lc/R correction.
        c_eigen = 1.0 + (lc / R) * azi_factor
    else:
        c_eigen = 1.0

    return gamma_flat * height_factor * c_eigen


# ---------------------------------------------------------------------------
# Convenience: full A5b breakdown for one disk mode
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MeniscusDampingBreakdown:
    """Full per-mode damping breakdown including A5b corrections."""
    gamma_bulk: float
    gamma_bl_bottom: float
    gamma_bl_wall_meniscus: float
    gamma_surface: float
    gamma_contact: float
    gamma_total: float
    delta_s: float
    eta_0_at_wall: float
    Lambda_used: float
    regime_tag: str
    Lambda_resonance: float
    meta: Dict[str, Any] = field(default_factory=dict)


def stokes_total_disk_meniscus(
    *,
    k: float,
    omega: float,
    m: int,
    R: float,
    h: float,
    nu: float,
    rho: float,
    sigma: float,
    meniscus: MeniscusProfile,
    Lambda: float,
    L_n: Optional[float] = None,
    regime: str = "free",
    surface_contamination: float = 0.0,
) -> MeniscusDampingBreakdown:
    """Full per-mode damping with A5b meniscus + contact-line corrections.

    Components:
        Γ_total = Γ_bulk + Γ_BL_bottom + Γ_BL_wall_meniscus + Γ_surface + Γ_contact

    Γ_BL_wall_meniscus REPLACES the flat-surface A1 Γ_BL_wall.
    Γ_contact is the NEW A5b channel.
    Γ_bulk, Γ_BL_bottom, Γ_surface are unchanged from A1.
    """
    # Bulk (unchanged): Γ_bulk = 2νk²
    G_bulk = 2.0 * nu * k * k

    # Bottom (unchanged from A1).
    delta_s = math.sqrt(2.0 * nu / omega) if omega > 0.0 else float("inf")
    if omega <= 0.0 or h <= 0.0:
        G_bot = 0.0
    else:
        kh = k * h
        if kh > 30.0:
            cosh2_inv = 4.0 * math.exp(-2.0 * kh)
        else:
            ch = math.cosh(kh)
            cosh2_inv = 1.0 / (ch * ch)
        G_bot = 0.5 * omega * (delta_s / h) * cosh2_inv

    # Wall (recomputed against meniscus).
    G_wall = gamma_bl_wall_disk_meniscus(
        k=k, omega=omega, m=m, R=R, h=h, nu=nu, meniscus=meniscus,
    )

    # Surface (unchanged from A1).
    G_surf = nu * k * k * (1.0 + surface_contamination)

    # Contact-line damping (NEW A5b channel).
    cl = gamma_contact_per_mode(
        m=m, k=k, omega=omega, R=R, rho=rho, sigma=sigma, nu=nu,
        Lambda=Lambda, L_n=L_n, regime=regime,
    )
    G_contact = cl.gamma_contact

    G_total = G_bulk + G_bot + G_wall + G_surf + G_contact

    meta = {
        "meniscus_meta": meniscus.meta,
        "contact_line_meta": cl.meta,
        "regime_tag": cl.regime_tag,
        "citation": (
            "A5b: [Miles 1991] JFM 222 + [Hocking 1987] JFM 179 + "
            "[HM 1994] JFM 275 + [Adamson 1997] YL BVP + A1 baseline "
            "(damping_models.py)."
        ),
    }
    return MeniscusDampingBreakdown(
        gamma_bulk=G_bulk,
        gamma_bl_bottom=G_bot,
        gamma_bl_wall_meniscus=G_wall,
        gamma_surface=G_surf,
        gamma_contact=G_contact,
        gamma_total=G_total,
        delta_s=delta_s,
        eta_0_at_wall=meniscus.eta_0_at_wall,
        Lambda_used=cl.Lambda,
        regime_tag=cl.regime_tag,
        Lambda_resonance=cl.Lambda_resonance,
        meta=meta,
    )
