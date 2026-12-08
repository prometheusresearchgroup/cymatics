"""Observables for the cymatic discovery simulator.

Per Section 7 of `tests/test_cymatic_discovery_simulator_description.md`:

    Observable 1 — peak positions on the substrate
        Local maxima of η(u, v, t) clustered across a time-averaged window.
        Output: list of (u_i, v_i), amplitudes, widths; peak count n;
        geometric arrangement (regular n-gon? Fibonacci spiral? other?).
        --> COMPARED TO: cipher Cone B angular polyhedron prediction
            (canonical_pts_v13 for matching n).

    Observable 2 — emergent symmetry order
        Fourier decomposition of η around the central axis. Dominant azimuthal
        mode m, secondary m, harmonic content.
        --> COMPARED TO: cipher Cone A frequency-range prediction OR cipher's
            symmetry-class classifier prediction (which integer m's win).

    Observable 3 — output radiation angular pattern (photon-shape proxy)
        Far-field radiation pattern from the surface oscillation η(u, v, t)
        treated as an antenna current. OAM-mode decomposition.
        --> MULTI-LAYER COMPARISON: combined Cone B (the m of the surface) and
            dimensional-trajectory (whether the substrate sits at the 3D or 4D
            regime alpha).

Each observable's cipher pre-registration is documented inline below. The
docstring header for each function lists the cipher layer it's pre-registered
against per the multi-layer framework.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Cipher layer tags (must match cipher_layer_predictions.py)
# ---------------------------------------------------------------------------

LAYER_CONE_A = "cone_a_bandwidth"
LAYER_CONE_B = "cone_b_spatial_polyhedron"
LAYER_DUAL_HOURGLASS = "dual_cone_hourglass"
LAYER_BICONE = "bicone_l0"
LAYER_GALACTIC_TOROID = "galactic_toroid_l_ge_1"
LAYER_DIMENSIONAL_TRAJECTORY = "dimensional_trajectory"
LAYER_NESTED_TOROID = "nested_toroid_logE"

ALL_LAYERS = (LAYER_CONE_A, LAYER_CONE_B, LAYER_DUAL_HOURGLASS, LAYER_BICONE,
              LAYER_GALACTIC_TOROID, LAYER_DIMENSIONAL_TRAJECTORY,
              LAYER_NESTED_TOROID)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PeakPositionsResult:
    """Output of Observable 1 — peak positions on the substrate.

    Pre-registered cipher layer: LAYER_CONE_B (the spatial angular polyhedron).
    """
    n_peaks: int
    peaks_u: Tuple[float, ...]
    peaks_v: Tuple[float, ...]
    peak_amplitudes: Tuple[float, ...]
    # Toroidal-azimuthal arrangement (along u): regular_ngon | spiral | irregular | none
    toroidal_arrangement: str
    # Mean residual of u_i from the nearest regular-n-gon u angle (rad).
    ngon_residual_mean: float
    cipher_layer_tested: str = LAYER_CONE_B
    notes: str = ""


@dataclass(frozen=True)
class SymmetryOrderResult:
    """Output of Observable 2 — emergent symmetry order via Fourier.

    Pre-registered cipher layer: LAYER_CONE_A (frequency-range / which orders
    are expressible at the active regime) OR cipher's symmetry-class classifier
    output (which integer m's win at this alpha). Both readings are recorded;
    the analysis layer chooses which is load-bearing per question asked.
    """
    dominant_m: int
    secondary_m: int
    spectrum_m: Tuple[float, ...]  # power at m = 0, 1, 2, ...
    prime_purity: float  # fraction of total power at prime m {2,3,5,7,11,13}
    cipher_layer_tested: str = LAYER_CONE_A
    notes: str = ""


@dataclass(frozen=True)
class RadiationPatternResult:
    """Output of Observable 3 — far-field radiation pattern + OAM decomposition.

    Pre-registered cipher layer: MULTI-LAYER. Combined LAYER_CONE_B (the
    surface-current m) + LAYER_DIMENSIONAL_TRAJECTORY (the dimensional regime
    at the active alpha) — the prediction is that OAM ℓ_phot = m of the
    surface, and the dimensional regime sets which m's are accessible.
    """
    oam_modes: Tuple[int, ...]
    oam_powers: Tuple[float, ...]
    dominant_oam_l: int
    # Angular intensity at a fixed observer distance, as I(theta) averaged over phi.
    theta_grid: Tuple[float, ...]
    intensity_theta: Tuple[float, ...]
    cipher_layer_tested: str = (LAYER_CONE_B + "+" + LAYER_DIMENSIONAL_TRAJECTORY)
    notes: str = ""


# ---------------------------------------------------------------------------
# Observable 1 — peak detection on the toroidal surface
# ---------------------------------------------------------------------------

def compute_peak_positions(eta_uv_avg: np.ndarray,
                             u_grid: np.ndarray,
                             v_grid: np.ndarray,
                             min_amp_frac: float = 0.30
                             ) -> PeakPositionsResult:
    """Locate peaks of the time-averaged |η|² field on the (u, v) grid.

    Cipher layer pre-registration: LAYER_CONE_B (angular polyhedron).

    Parameters
    ----------
    eta_uv_avg : 2D array, shape (n_u, n_v)
        Time-averaged squared surface displacement |η|² at each grid point.
    u_grid, v_grid : 1D arrays
        Grid axes (u in [0, 2π], v in [0, 2π]).
    min_amp_frac : float
        Peak must exceed this fraction of the global max to count.

    Returns
    -------
    PeakPositionsResult
    """
    if eta_uv_avg.shape != (len(u_grid), len(v_grid)):
        raise ValueError("eta_uv_avg shape must match (len(u_grid), len(v_grid))")

    n_u, n_v = eta_uv_avg.shape
    max_val = float(np.max(eta_uv_avg))
    threshold = min_amp_frac * max_val

    peaks_u: List[float] = []
    peaks_v: List[float] = []
    peak_amps: List[float] = []

    # Simple discrete local-maximum detection with wrap-around in u and v.
    for i in range(n_u):
        for j in range(n_v):
            val = eta_uv_avg[i, j]
            if val < threshold:
                continue
            # Compare to 8 neighbors with wrap-around.
            is_peak = True
            for di in (-1, 0, 1):
                if not is_peak:
                    break
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ii = (i + di) % n_u
                    jj = (j + dj) % n_v
                    if eta_uv_avg[ii, jj] > val:
                        is_peak = False
                        break
            if is_peak:
                peaks_u.append(float(u_grid[i]))
                peaks_v.append(float(v_grid[j]))
                peak_amps.append(float(val))

    n_peaks = len(peaks_u)

    # Toroidal-azimuthal arrangement check: collapse to u angles (where most of
    # the cipher Cone B angular polyhedron prediction lives, modulo poloidal
    # banding).
    arrangement, residual = _classify_u_arrangement(peaks_u, peak_amps)

    return PeakPositionsResult(
        n_peaks=n_peaks,
        peaks_u=tuple(peaks_u),
        peaks_v=tuple(peaks_v),
        peak_amplitudes=tuple(peak_amps),
        toroidal_arrangement=arrangement,
        ngon_residual_mean=residual,
    )


def _classify_u_arrangement(peaks_u: Sequence[float],
                              peak_amps: Sequence[float]) -> Tuple[str, float]:
    """Classify the toroidal-azimuthal arrangement of peaks.

    Returns (arrangement_label, mean_ngon_residual_rad).

    arrangement_label is one of:
      'regular_ngon' : peaks equally spaced in u (modulo 2π/n)
      'spiral'       : peaks lie on a Fibonacci-like spiral (non-equal spacing)
      'irregular'    : no clean pattern
      'none'         : zero or one peak
    """
    n = len(peaks_u)
    if n < 2:
        return "none", float("nan")

    # Sort by u.
    arr = sorted(peaks_u)
    # Compute spacing in u between adjacent peaks (wrap-around).
    spacings = []
    for i in range(n):
        next_u = arr[(i + 1) % n]
        if i == n - 1:
            d = (next_u + 2.0 * math.pi) - arr[i]
        else:
            d = next_u - arr[i]
        spacings.append(d)
    mean_spacing = sum(spacings) / n
    expected_ngon = 2.0 * math.pi / n
    # Residual from regular-n-gon: average |spacing - expected|.
    residual = sum(abs(s - expected_ngon) for s in spacings) / n

    # Heuristic thresholds.
    if residual < 0.15 * expected_ngon:
        return "regular_ngon", residual
    if residual < 0.45 * expected_ngon:
        return "irregular", residual
    return "spiral", residual


# ---------------------------------------------------------------------------
# Observable 2 — emergent symmetry order via azimuthal Fourier
# ---------------------------------------------------------------------------

CIPHER_PRIMES = (2, 3, 5, 7, 11, 13)


def compute_symmetry_order(eta_uv_avg: np.ndarray,
                             u_grid: np.ndarray,
                             m_max: int = 20
                             ) -> SymmetryOrderResult:
    """Decompose the azimuthal (u-direction) structure into Fourier modes.

    Cipher layer pre-registration: LAYER_CONE_A (which orders are expressible
    at the active regime). The observable is the integer m at which the power
    peaks; cipher Cone A predicts that the active regime's allowed m's are
    a subset of the cipher vocabulary {2,3,5,7,11,13} for the prime axis
    and {2,3,4,6,8,12,24} for the composite axis.

    Parameters
    ----------
    eta_uv_avg : 2D array, shape (n_u, n_v)
        Time-averaged |η|² field.
    u_grid : 1D array
        Toroidal angle axis (u in [0, 2π]).
    m_max : int
        Highest m to report.

    Returns
    -------
    SymmetryOrderResult
    """
    n_u = eta_uv_avg.shape[0]
    # Average over v to isolate the u-azimuthal structure.
    f_u = np.mean(eta_uv_avg, axis=1)
    # FFT over u (with proper handling of u in [0, 2π)).
    F = np.fft.rfft(f_u)
    power = np.abs(F) ** 2
    if m_max + 1 > len(power):
        m_max = len(power) - 1
    power = power[: m_max + 1]
    total_power = float(np.sum(power[1:]))  # ignore DC

    if total_power <= 0.0:
        return SymmetryOrderResult(
            dominant_m=0,
            secondary_m=0,
            spectrum_m=tuple(float(p) for p in power),
            prime_purity=0.0,
        )

    # Find dominant and secondary m's (excluding m=0).
    nonzero = power[1:]
    order = np.argsort(nonzero)[::-1]
    dominant_m = int(order[0] + 1)
    secondary_m = int(order[1] + 1) if len(order) > 1 else 0

    prime_power = sum(float(power[m]) for m in CIPHER_PRIMES if m < len(power))
    prime_purity = prime_power / total_power if total_power > 0 else 0.0

    return SymmetryOrderResult(
        dominant_m=dominant_m,
        secondary_m=secondary_m,
        spectrum_m=tuple(float(p) for p in power),
        prime_purity=float(prime_purity),
    )


# ---------------------------------------------------------------------------
# Observable 3 — far-field radiation pattern + OAM decomposition
# ---------------------------------------------------------------------------

def compute_radiation_pattern(eta_uv_oscillating: np.ndarray,
                                u_grid: np.ndarray,
                                v_grid: np.ndarray,
                                geometry,  # TorusGeometry — circular import-safe via duck typing
                                m_max_oam: int = 12,
                                n_theta: int = 91
                                ) -> RadiationPatternResult:
    """Compute the far-field radiation pattern + OAM-mode decomposition.

    Cipher layer pre-registration: MULTI-LAYER (LAYER_CONE_B + LAYER_DIMENSIONAL_
    TRAJECTORY). Prediction: the dominant OAM ℓ_phot equals the dominant
    azimuthal mode m of the surface oscillation (so OAM-ℓ ↔ surface-m is a
    direct mapping for a torus-surface antenna), and the dimensional regime
    (alpha) sets which m's are even accessible.

    Method (Phase 1 — simple scalar antenna model):
    The surface oscillation η(u, v, t) ∝ η_uv · cos(ω t). Treat each surface
    patch as a small vertical electric dipole element with amplitude
    proportional to η. Far-field intensity at direction (theta, phi) is

        I(theta, phi) ∝ |Σ_{i,j} eta_ij · exp(i k_rad · r_ij · sin(theta)
                                              · cos(phi - phi_ij))|²

    where r_ij and phi_ij are the position of patch (i, j) in the equatorial
    plane and k_rad is the wavenumber at the response frequency (taken as the
    Faraday-subharmonic = drive / 2). The OAM decomposition projects the
    far-field complex amplitude E(theta_max, phi) onto exp(i ℓ phi) modes.

    For Phase 1, we use a SIMPLIFIED OAM projection: take the azimuthal Fourier
    transform of the complex amplitude on a ring at theta = π/2 (the equator
    of the radiation pattern). This is the simplest OAM probe and is enough to
    test the prediction OAM ℓ_phot = m for surface-m.

    Parameters
    ----------
    eta_uv_oscillating : 2D array shape (n_u, n_v)
        The COMPLEX amplitude of the surface oscillation (real and imaginary
        parts capture phase). For a real-valued standing wave η(u, v) cos(ω t),
        callers should pass η(u, v) as a real array.
    u_grid, v_grid : 1D arrays
    geometry : TorusGeometry
    m_max_oam : int
    n_theta : int
        Number of theta samples in [0, π].

    Returns
    -------
    RadiationPatternResult
    """
    n_u = len(u_grid)
    n_v = len(v_grid)
    assert eta_uv_oscillating.shape == (n_u, n_v)

    R = geometry.R
    r = geometry.r

    # Compute patch positions in 3D Cartesian.
    U, V = np.meshgrid(u_grid, v_grid, indexing="ij")
    X = (R + r * np.cos(V)) * np.cos(U)
    Y = (R + r * np.cos(V)) * np.sin(U)
    Z = r * np.sin(V)
    # Equatorial projection: (rho, phi) where rho = sqrt(X² + Y²), phi = atan2(Y, X).
    rho_ij = np.sqrt(X ** 2 + Y ** 2)
    phi_ij = np.arctan2(Y, X)
    # The z-coordinate is suppressed in the Phase 1 simplified model
    # (we project onto the equatorial plane). z stays available for Phase 2's
    # full 3D form-factor.

    # Surface-area weight per patch in the (u, v) grid for trapezoidal sums.
    du = u_grid[1] - u_grid[0]
    dv = v_grid[1] - v_grid[0]
    # Jacobian: dA = r (R + r cos v) du dv on the torus surface.
    dA = r * (R + r * np.cos(V)) * du * dv  # shape (n_u, n_v)

    # Choose k_rad = 2 pi / lambda_rad. Phase 1 assumption: lambda_rad ~ 2 pi R / m
    # for the dominant m; for now we use a fixed dimensionless k·R = 1 (typical
    # antenna in the radiation-zone regime). Phase 2 should compute k_rad from
    # the actual response frequency via dispersion.
    k_rad_R = 1.0  # k_rad · R, dimensionless

    theta_grid = np.linspace(0.0, math.pi, n_theta)
    # We compute I(theta) averaged over phi by sweeping a ring at each theta.
    n_phi_obs = 64
    phi_obs = np.linspace(0.0, 2.0 * math.pi, n_phi_obs, endpoint=False)
    intensity_theta = np.zeros(n_theta)

    # We also keep a complex amplitude on a single observer ring at theta=π/2
    # for the OAM projection.
    E_ring_phi = np.zeros(n_phi_obs, dtype=complex)

    # Iterate over observer directions. For each theta, accumulate
    # complex amplitude E(theta, phi) by summing patches' contributions.
    for it, theta in enumerate(theta_grid):
        # k_rad · r_ij_eff at observer (theta, phi) = k_rad · rho_ij sin(theta).
        kr_sin = k_rad_R / R * rho_ij * math.sin(theta)
        # Pre-multiply patch contributions.
        weights = eta_uv_oscillating * dA  # shape (n_u, n_v)
        for ip, phi in enumerate(phi_obs):
            # exp(i k_rad rho_ij sin(theta) cos(phi - phi_ij))
            phase = kr_sin * np.cos(phi - phi_ij)
            E = np.sum(weights * np.exp(1j * phase))
            intensity_theta[it] += float(np.abs(E) ** 2)
            if abs(theta - math.pi / 2) < 1e-6:
                E_ring_phi[ip] = E
        # Average over phi.
        intensity_theta[it] /= n_phi_obs

    # If theta=π/2 wasn't exactly in the grid (likely; n_theta=91 puts π/2 at index 45),
    # recompute the ring explicitly.
    theta_eq = math.pi / 2
    kr_sin_eq = k_rad_R / R * rho_ij * math.sin(theta_eq)
    weights = eta_uv_oscillating * dA
    for ip, phi in enumerate(phi_obs):
        phase = kr_sin_eq * np.cos(phi - phi_ij)
        E_ring_phi[ip] = np.sum(weights * np.exp(1j * phase))

    # OAM decomposition: FFT of E_ring_phi over phi gives modes ℓ = 0, 1, 2, ...
    L = np.fft.fft(E_ring_phi)
    # FFT of length n_phi_obs gives modes 0, 1, ..., n_phi/2 (positive ℓ) and
    # n_phi/2+1, ..., n_phi-1 (negative ℓ). We report positive-ℓ powers.
    oam_powers_arr = np.abs(L[: m_max_oam + 1]) ** 2 / (n_phi_obs ** 2)
    oam_modes = tuple(range(m_max_oam + 1))
    oam_powers = tuple(float(p) for p in oam_powers_arr)
    # Dominant OAM (excluding ℓ=0).
    if len(oam_powers_arr) > 1:
        dominant_oam_l = int(np.argmax(oam_powers_arr[1:]) + 1)
    else:
        dominant_oam_l = 0

    return RadiationPatternResult(
        oam_modes=oam_modes,
        oam_powers=oam_powers,
        dominant_oam_l=dominant_oam_l,
        theta_grid=tuple(float(t) for t in theta_grid),
        intensity_theta=tuple(float(i) for i in intensity_theta),
    )


# ---------------------------------------------------------------------------
# Pre-registration documentation (machine-readable)
# ---------------------------------------------------------------------------

OBSERVABLE_LAYER_REGISTRATION: Dict[str, Dict[str, str]] = {
    "peak_positions": {
        "cipher_layer": LAYER_CONE_B,
        "predicted_against": "canonical_pts_v13(n) for the matching emergent n",
        "rationale": (
            "Peak positions on the toroidal substrate are the spatial angular "
            "geometry. Cone B reads the angular polyhedron at a shell. Pre-"
            "registered comparison: emergent peaks at count n vs canonical_pts(n) "
            "geometry."
        ),
        "null_check": (
            "Construction-equality: a random-vocabulary baseline (n peaks at "
            "uniform-random u angles) should NOT score as well as canonical_pts(n) "
            "on regular-n-gon residual."
        ),
    },
    "symmetry_order": {
        "cipher_layer": LAYER_CONE_A,
        "predicted_against": (
            "Cipher's frequency-range vocabulary at the active alpha "
            "(3D regime alpha=36°: primes {3,5,7}; 4D regime alpha=45°: "
            "composites {6,12,24})"
        ),
        "rationale": (
            "Cone A reads frequency-range expressible at a dimensional position. "
            "Dominant m of the azimuthal Fourier picks one such expressible "
            "mode. Pre-registered: at alpha=36° dominant m should sit in "
            "{3,5,7}; at alpha=45° in {6,12,24}."
        ),
        "null_check": (
            "Construction-equality: a NON-cipher prediction (e.g. m = 4 or m = "
            "10) at the same alpha. If the simulator produces m = 4 the cipher "
            "Cone A prediction fails. If it produces 3 / 5 / 7 the prediction "
            "lands."
        ),
    },
    "radiation_pattern": {
        "cipher_layer": LAYER_CONE_B + "+" + LAYER_DIMENSIONAL_TRAJECTORY,
        "predicted_against": (
            "Dominant OAM ℓ_phot equals dominant surface m at the active alpha; "
            "dimensional-trajectory sets which m's are accessible at that alpha."
        ),
        "rationale": (
            "An antenna with surface m-fold symmetry radiates OAM ℓ = m. The "
            "dimensional-trajectory layer constrains which m's the substrate "
            "produces in the first place. Two layers combined predict ℓ_phot."
        ),
        "null_check": (
            "Construction-equality: if OAM ℓ_phot ≠ surface m, the surface-m -> "
            "OAM-ℓ mapping fails. If the surface m matches but OAM is not the "
            "predicted ℓ, the antenna-coupling step has independent content."
        ),
    },
}
