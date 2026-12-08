"""Three drive conventions for the cymatic discovery simulator.

Per Section 5 of `tests/test_cymatic_discovery_simulator_description.md`:

    Drive 1 — broadband / white noise
        Random-phase vertical drive with flat power spectrum across a band.
        Purpose: let the substrate's own eigenmodes select themselves.

    Drive 2 — linear-aufbau frequency series
        Drives at f_k = f_0 · k for k = 1, 2, 3, ...
        Replicates finding 107's F-COLOR-4 LINEAR aufbau convention.
        Anchor f_0 = the lowest Faraday-resonant frequency of the geometry.

    Drive 3 — single-frequency sweep, K-nacci-forcing OFF
        Single sine wave at f, swept across f in [f_min, f_max] Hz.
        Constraint: drive frequencies NOT pre-selected at K-nacci-related
        ratios (avoid Faraday-bicritical 4:5, 6:7 etc. already validated
        by F-CYM-6).

    Drive 4 — two-frequency / bicritical composite drive (ADDITIVE, Phase 2)
        a(t) = amp1·cos(2π f1 t + φ1) + amp2·cos(2π f2 t + φ2)
        with f2 = (m/n)·f1 in a small-integer ratio m:n. This is the
        composite drive that F-CYM-6 (finding 79, VALIDATED 9/9) established
        is REQUIRED to reach 12-fold Faraday quasipatterns — every documented
        12-fold case (Edwards-Fauve 4:5, Westra 6:7, Epstein-Fineberg
        bicritical D4↔D6, Arbell-Fineberg 2:3) uses a two-frequency drive;
        zero single-frequency 12-fold reports exist. This class is purely
        ADDITIVE — it does not change any of the three existing drives — and
        it lets the discovery simulator REACH the F-CYM-6 regime rather than
        only catalog it from the literature.

All four drives produce a vertical acceleration a_drive(t). Faraday's
subharmonic mechanism means surface waves respond at f_drive / 2.

The driver functions in this module are PARAMETERIZED, not pre-resolved into
mode picks. The simulator's job is to discover which modes get excited.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Drive type tags (string constants for logging / metadata)
# ---------------------------------------------------------------------------

DRIVE_BROADBAND = "broadband"
DRIVE_LINEAR_AUFBAU = "linear_aufbau"
DRIVE_SINGLE_FREQ = "single_freq"
DRIVE_TWO_FREQ = "two_freq"
DRIVE_MHD_OAM = "mhd_oam"

DRIVE_TYPES = (DRIVE_BROADBAND, DRIVE_LINEAR_AUFBAU, DRIVE_SINGLE_FREQ,
               DRIVE_TWO_FREQ, DRIVE_MHD_OAM)


# ---------------------------------------------------------------------------
# Drive specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BroadbandDriveSpec:
    """Broadband white-noise drive.

    Attributes
    ----------
    f_low_hz, f_high_hz : float
        Frequency band (inclusive). Outside [f_low, f_high] the spectral
        density is zero.
    amp : float
        Per-component vertical-acceleration amplitude (m/s²); each random-phase
        sinusoid in the band has this amplitude. Net RMS drive scales with
        sqrt(number-of-components).
    n_components : int
        Number of discrete frequency components used to synthesize the broadband
        signal. Each at a uniformly spaced frequency in [f_low, f_high] with
        random initial phase.
    seed : int
        RNG seed for reproducibility.
    """
    f_low_hz: float = 0.5
    f_high_hz: float = 50.0
    amp: float = 0.10
    n_components: int = 200
    seed: int = 0

    def synthesize(self, t: np.ndarray) -> np.ndarray:
        """Return a(t), the vertical acceleration time series.

        Each component is amp * cos(2π f_i t + φ_i) with f_i uniformly spaced
        in [f_low, f_high] and φ_i uniformly random in [0, 2π).
        """
        rng = np.random.default_rng(self.seed)
        freqs = np.linspace(self.f_low_hz, self.f_high_hz, self.n_components)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=self.n_components)
        # Outer broadcast: shape (n_components, len(t)).
        a = np.zeros_like(t)
        for f, phi in zip(freqs, phases):
            a += self.amp * np.cos(2.0 * math.pi * f * t + phi)
        return a


@dataclass(frozen=True)
class LinearAufbauDriveSpec:
    """Linear-aufbau frequency series.

    a(t) = sum_k amp_k · cos(2π f_k t)
    f_k = f0 · k for k = 1..n_orders.

    Per Section 5.2: f0 anchored at the lowest Faraday-resonant frequency
    of the geometry (caller computes this from dispersion).
    """
    f0_hz: float
    n_orders: int = 6
    amp: float = 0.15
    # Per-order amplitude scaling. If None, use uniform amp at every order.
    amps_per_order: Tuple[float, ...] | None = None

    def synthesize(self, t: np.ndarray) -> np.ndarray:
        a = np.zeros_like(t)
        for k in range(1, self.n_orders + 1):
            amp_k = self.amp if self.amps_per_order is None else self.amps_per_order[k - 1]
            f_k = self.f0_hz * k
            a += amp_k * np.cos(2.0 * math.pi * f_k * t)
        return a


@dataclass(frozen=True)
class SingleFreqDriveSpec:
    """Single-frequency drive.

    Per Section 5.3: f swept across [f_min, f_max] in steps of df. Each
    simulation runs at one single frequency at a time; the caller drives
    the sweep externally by iterating.
    """
    f_hz: float
    amp: float = 0.20

    def synthesize(self, t: np.ndarray) -> np.ndarray:
        return self.amp * np.cos(2.0 * math.pi * self.f_hz * t)


@dataclass(frozen=True)
class TwoFrequencyDriveSpec:
    """Two-frequency / bicritical composite drive (Phase 2, ADDITIVE).

    a(t) = amp1·cos(2π f1 t + phase1_rad)
         + amp2·cos(2π f2 t + phase2_rad)

    with f2 = (m_ratio / n_ratio)·f1, a small-integer ratio. This is the
    canonical composite Faraday drive — see finding 79 / F-CYM-6: a 12-fold
    Faraday quasipattern requires the two parametric tongues (typically a
    D4-like and a D6-like sub-pattern) to be marginally driven at once so
    they superlattice into apparent D12.

    Attributes
    ----------
    f1_hz : float
        First (typically lower) drive frequency in Hz.
    m_ratio, n_ratio : int
        Small integers defining f2 = (m_ratio / n_ratio)·f1. Canonical
        F-CYM-6 ratios: 4:5, 6:7, 2:3, 8:9. (m_ratio, n_ratio) need not be
        coprime but should be small; with m > n, f2 > f1.
    amp1, amp2 : float
        Per-component vertical-acceleration amplitudes (m/s²) of the two
        drive components. The relative weight amp2/amp1 controls which
        parametric tongue dominates; near-equal amplitudes sit closest to
        the bicritical point.
    phase1_rad, phase2_rad : float
        Initial phases (radians) of the two components. The RELATIVE phase
        phase2 - phase1 is the bicritical control parameter — in the
        weakly-nonlinear theory (Skeldon & Porter 2011) it tunes the
        resonant-triad coupling that selects 12-fold vs other quasipatterns.

    Notes
    -----
    This drive is NOT subject to the Drive-3 "K-nacci-forcing OFF"
    constraint: F-CYM-6 EXPECTS small-integer m:n ratios — that is the
    physics being modelled, declared in the per-substrate reading registry,
    not a smuggled cipher input. The substrate still freely selects which
    modes grow; the drive only supplies two parametric tongues.
    """
    f1_hz: float
    m_ratio: int = 6
    n_ratio: int = 7
    amp1: float = 0.20
    amp2: float = 0.20
    phase1_rad: float = 0.0
    phase2_rad: float = 0.0

    @property
    def f2_hz(self) -> float:
        """Second drive frequency f2 = (m_ratio / n_ratio)·f1."""
        return self.f1_hz * self.m_ratio / self.n_ratio

    @property
    def ratio_label(self) -> str:
        """Small-integer ratio label, e.g. '6:7'."""
        return f"{self.m_ratio}:{self.n_ratio}"

    def synthesize(self, t: np.ndarray) -> np.ndarray:
        a = self.amp1 * np.cos(2.0 * math.pi * self.f1_hz * t + self.phase1_rad)
        a = a + self.amp2 * np.cos(2.0 * math.pi * self.f2_hz * t
                                   + self.phase2_rad)
        return a


@dataclass(frozen=True)
class MHDOAMDrive:
    """Magnetohydrodynamic OAM body-force drive — Substrate C (ADDITIVE, Phase 3).

    Physical picture (the new physics introduced by Substrate C — the liquid-
    metal MHD-coupled cymatic substrate per Architecture E receiver):

      A structured EM field carrying orbital angular momentum (ℓ, σ) — the
      "folded photon" of Architecture E — is incident on a conductive liquid
      (Galinstan / mercury) pool. The oscillating EM field induces eddy
      currents J in the liquid; the static (or co-rotating) magnetic field
      component B produces a Lorentz body force per unit volume

          f_body(r, θ, t) = J × B

      whose azimuthal structure inherits the m = ℓ-fold periodicity of the
      incident OAM mode. f_body is surface-localized to within the EM skin
      depth δ_skin = sqrt(2 / (μ_0 σ ω)).

    SIMPLIFICATION (declared explicitly per discipline requirement):
      We do NOT solve the full induction PDE (∂B/∂t = ∇×(v×B) + (1/μ_0σ) ∇²B
      coupled to Navier-Stokes). Instead we PARAMETERIZE the resulting body
      force as a surface-localized azimuthal pattern

          f_body(r=R_disk, θ, t) = F_amp · cos(m·θ - ω_drive·t - φ_oam)

      i.e. a rotating m-fold ring force that imprints onto the free surface as
      an effective surface pressure. F_amp scales nominally as
      (E_field² · σ_liquid · δ_skin) for context, but is exposed as a single
      knob ``amp`` in this discovery tool. The full induction PDE is queued
      for Phase 4 if Phase 3 motivates it.

    The drive's projection onto a Bessel-disk eigenmode J_m'(k r)·cos(m'·θ)
    is non-zero only for m' = m (azimuthal orthogonality) — that is the
    physical OAM-to-mode selection rule the simulator EXHIBITS. The radial
    overlap with J_m(k r) at r = R_disk is the residual coupling strength.

    Attributes
    ----------
    m_oam : int
        OAM azimuthal order (ℓ in the photon-shape spec). The body-force
        pattern is cos(m_oam·θ - ω_drive·t).
    f_drive_hz : float
        Drive frequency in Hz. Surface response is linear (NOT subharmonic):
        an MHD body-force pumps the surface directly at f_drive, in contrast
        to Faraday which is parametric and subharmonic at f_drive/2.
    amp : float
        Body-force amplitude (in units of effective vertical acceleration
        equivalent, m/s², for consistency with the scalar Faraday drives).
        Scales nominally with (E_RF² · σ_liquid · skin_depth); exposed here as
        a single knob.
    phase_oam_rad : float
        Initial OAM phase φ_oam. Sets the spatial origin of the rotating force.
    sense : int
        Helicity / chirality sign: +1 for prograde (force rotates with +θ),
        -1 for retrograde. Mirrors σ of the incident photon. Default +1.
    skin_depth_m : float
        EM skin depth for context/logging — δ_skin = sqrt(2/(μ_0 σ ω)). For
        Galinstan at 100 Hz: ~27 mm (full-pool penetration); at 10 kHz: ~2.7
        mm (true surface forcing). Default 0.027 m (Galinstan @ 100 Hz). The
        simulator's modal model treats the force as surface-localized
        regardless; this field is for honest reporting.

    Notes
    -----
    * Construction-equality DISCIPLINE: setting m_oam = m and reading a clean
      m-fold response is CIRCULAR by orthogonality of cos(m θ) basis. The
      simulator must additionally demonstrate that (a) when the force pattern
      is time-varying with a DIFFERENT instantaneous shape, the resonant
      response still selects m; or (b) at sub-resonant amplitude, mode-coupling
      (radial overlap) selects a different m'. The self-test exercises both
      points to show the simulator CAN see construction-equality.
    * Returns a function from (t, theta) -> body-force(theta) — NOT a scalar
      a(t) like the Faraday drives. The substrate-C integrator dispatches on
      MHDOAMDrive instances vs scalar DriveSpec instances.
    """
    m_oam: int = 3
    f_drive_hz: float = 8.0
    amp: float = 1.0      # m/s² equivalent surface forcing
    phase_oam_rad: float = 0.0
    sense: int = +1       # +1 prograde, -1 retrograde
    skin_depth_m: float = 0.027  # Galinstan @ 100 Hz

    def synthesize_spatial(self, t: np.ndarray,
                            theta: np.ndarray) -> np.ndarray:
        """Body-force pattern f(t, θ) for the rotating-m-fold drive.

        Returns a 2D array shape (len(t), len(theta)):

            f(t, θ) = amp · cos(m·θ - sense·ω_drive·t - φ_oam)

        Used by the substrate-C integrator: at each timestep, projection onto
        the cos(m'·θ) modal basis is non-zero only for m' = m (orthogonality
        of azimuthal harmonics).
        """
        omega = 2.0 * math.pi * self.f_drive_hz
        # Outer-product layout: rows = time, cols = θ.
        # f(t,θ) = amp · cos(m θ - s ω t - φ).
        T = t.reshape(-1, 1)
        TH = theta.reshape(1, -1)
        return self.amp * np.cos(self.m_oam * TH
                                 - self.sense * omega * T
                                 - self.phase_oam_rad)

    def modal_coupling_coeffs(self, t: np.ndarray,
                                m_grid: np.ndarray) -> np.ndarray:
        """Per-mode forcing coefficient F_m'(t) for m' in m_grid.

        The cos(m·θ - sωt - φ) field projects onto a cos(m'·θ) modal basis as:

            ∫ cos(m θ - sωt - φ) cos(m' θ) dθ / (2π)
              = (1/2) cos(sωt + φ)   if m' = m
              = 0                      otherwise (azimuthal orthogonality).

        Returns array shape (len(t), len(m_grid)) of the time-varying forcing
        coefficient onto each modal m'.
        """
        omega = 2.0 * math.pi * self.f_drive_hz
        F = np.zeros((len(t), len(m_grid)))
        # Only the m' = m_oam column is non-zero (clean orthogonal projection).
        for j, mp in enumerate(m_grid):
            if int(mp) == self.m_oam:
                F[:, j] = self.amp * 0.5 * np.cos(
                    self.sense * omega * t + self.phase_oam_rad
                )
        return F


# Union type for drive specs (simulator dispatches on isinstance).
DriveSpec = (BroadbandDriveSpec | LinearAufbauDriveSpec | SingleFreqDriveSpec
             | TwoFrequencyDriveSpec | MHDOAMDrive)


# ---------------------------------------------------------------------------
# Sweep helper (sequence of single-frequency runs)
# ---------------------------------------------------------------------------

def single_freq_sweep(f_min_hz: float, f_max_hz: float, df_hz: float,
                       amp: float = 0.20) -> List[SingleFreqDriveSpec]:
    """Return a list of single-frequency drive specs covering [f_min, f_max].

    Per Section 5.3 the default sweep is [1, 30] Hz in 0.1 Hz steps. Caller
    runs each spec in turn.
    """
    if df_hz <= 0.0:
        raise ValueError("df_hz must be positive")
    n_steps = int(math.floor((f_max_hz - f_min_hz) / df_hz)) + 1
    freqs = [f_min_hz + i * df_hz for i in range(n_steps)]
    return [SingleFreqDriveSpec(f_hz=f, amp=amp) for f in freqs]


# ---------------------------------------------------------------------------
# Drive metadata for logging
# ---------------------------------------------------------------------------

def drive_label(spec: DriveSpec) -> str:
    """Short human-readable label for a drive (used in output paths)."""
    if isinstance(spec, BroadbandDriveSpec):
        return (f"broadband_{spec.f_low_hz:.1f}-{spec.f_high_hz:.1f}Hz_"
                f"n{spec.n_components}_seed{spec.seed}")
    if isinstance(spec, LinearAufbauDriveSpec):
        return f"linear_aufbau_f0={spec.f0_hz:.2f}Hz_n{spec.n_orders}"
    if isinstance(spec, SingleFreqDriveSpec):
        return f"single_{spec.f_hz:.2f}Hz"
    if isinstance(spec, TwoFrequencyDriveSpec):
        return (f"twofreq_f1={spec.f1_hz:.2f}Hz_{spec.m_ratio}-{spec.n_ratio}_"
                f"f2={spec.f2_hz:.2f}Hz")
    if isinstance(spec, MHDOAMDrive):
        return (f"mhd_oam_m{spec.m_oam}_f={spec.f_drive_hz:.2f}Hz_"
                f"s{'+' if spec.sense >= 0 else '-'}")
    raise TypeError(f"unknown drive spec type {type(spec).__name__}")


def drive_type_tag(spec: DriveSpec) -> str:
    if isinstance(spec, BroadbandDriveSpec):
        return DRIVE_BROADBAND
    if isinstance(spec, LinearAufbauDriveSpec):
        return DRIVE_LINEAR_AUFBAU
    if isinstance(spec, SingleFreqDriveSpec):
        return DRIVE_SINGLE_FREQ
    if isinstance(spec, TwoFrequencyDriveSpec):
        return DRIVE_TWO_FREQ
    if isinstance(spec, MHDOAMDrive):
        return DRIVE_MHD_OAM
    raise TypeError(f"unknown drive spec type {type(spec).__name__}")
