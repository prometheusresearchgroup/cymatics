"""Torus geometry for the cymatic discovery simulator.

Per `tests/test_cymatic_discovery_simulator_description.md` Section 3 (locked):

The torus is parameterized by the HOLE-ANGLE α (the user's primary control).
We adopt **Option A** (the proposed convention):

    α = atan((R - r) / r)

where R is the major radius (axis to tube center) and r is the minor radius
(tube cross-section radius). α is the half-angle subtended at the origin by the
inner-top-corner of the tube, measured from the central z-axis.

Equivalently:
    (R - r) / r = tan(α)
    R / r = 1 + tan(α)
    r / R = 1 / (1 + tan(α))

Named regime presets (locked):
    α = 0°    -> horn torus (R = r, r/R = 1.000) — bicone-limit
    α = 36°   -> 3D pentagonal / phi regime (r/R = 0.579)
    α = 45°   -> 4D isoclinic / 24-cell regime (r/R = 0.500)
    α = 61.7° -> canonical_pts_toroidal default (r/R = 0.350) historical
    α = 75°   -> standard donut (r/R = 0.211)
    α -> 90°  -> flat-disk limit (r/R -> 0)

This file ONLY parameterizes geometry. Dispersion, drives, observables live in
other modules. The torus surface is parameterized by:
    u in [0, 2π] — toroidal angle (around the major axis)
    v in [0, 2π] — poloidal angle (around the tube cross-section)

Cartesian embedding in 3D:
    x = (R + r·cos(v)) · cos(u)
    y = (R + r·cos(v)) · sin(u)
    z = r·sin(v)

For the flat-torus eigenmode approximation valid in the limit r << R:
    k² ≈ (m_u / R)² + (m_v / r)²
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Locked convention: Option A (per Section 3 of the design doc)
# ---------------------------------------------------------------------------

ALPHA_BICONE_DEG = 0.0
ALPHA_3D_REGIME_DEG = 36.0    # pentagonal / phi / K-nacci
ALPHA_4D_REGIME_DEG = 45.0    # isoclinic / 24-cell
ALPHA_CANONICAL_TOROIDAL_DEG = 61.7  # historical canonical_pts_toroidal default
ALPHA_STANDARD_DONUT_DEG = 75.0

NAMED_PRESETS: Dict[str, float] = {
    "bicone_limit": ALPHA_BICONE_DEG,
    "3D_regime": ALPHA_3D_REGIME_DEG,
    "4D_regime": ALPHA_4D_REGIME_DEG,
    "canonical_toroidal": ALPHA_CANONICAL_TOROIDAL_DEG,
    "standard_donut": ALPHA_STANDARD_DONUT_DEG,
}


# ---------------------------------------------------------------------------
# Geometry container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TorusGeometry:
    """A torus parameterized by hole-angle alpha (degrees).

    Attributes
    ----------
    alpha_deg : float
        Hole-angle in degrees, the user's primary geometric control. Maps to
        r/R via Option A: r/R = 1 / (1 + tan(alpha)).
    R : float
        Major radius (meters). Set independently; sets the overall length scale.
    r : float
        Minor radius (meters), derived from alpha and R via the locked convention.
    depth_h : float
        Fluid layer depth on the torus surface (meters). Used in the dispersion
        relation. Default 2 cm follows the predecessor simulator.
    """

    alpha_deg: float
    R: float
    r: float
    depth_h: float

    @classmethod
    def from_alpha(cls, alpha_deg: float, R: float = 0.08,
                    depth_h: float = 0.020) -> "TorusGeometry":
        """Construct a TorusGeometry from alpha and R.

        Parameters
        ----------
        alpha_deg : float
            Hole-angle in degrees (Option A convention).
        R : float
            Major radius in meters. Default 8 cm (matches predecessor).
        depth_h : float
            Fluid depth in meters. Default 2 cm.

        Returns
        -------
        TorusGeometry
        """
        if alpha_deg <= 0.0:
            # Horn-torus / bicone limit: r = R.
            r = R
        elif alpha_deg >= 90.0:
            raise ValueError("alpha_deg must be strictly less than 90 "
                             "(flat-disk limit is non-physical for a torus)")
        else:
            # r/R = 1 / (1 + tan(alpha)) per Option A.
            r = R / (1.0 + math.tan(math.radians(alpha_deg)))
        return cls(alpha_deg=alpha_deg, R=R, r=r, depth_h=depth_h)

    @classmethod
    def from_preset(cls, preset_name: str, R: float = 0.08,
                     depth_h: float = 0.020) -> "TorusGeometry":
        """Construct from a named preset ('3D_regime', '4D_regime', etc.)."""
        if preset_name not in NAMED_PRESETS:
            raise KeyError(f"unknown preset {preset_name!r}; "
                           f"available: {sorted(NAMED_PRESETS)}")
        return cls.from_alpha(NAMED_PRESETS[preset_name], R=R, depth_h=depth_h)

    @property
    def aspect_ratio(self) -> float:
        """r / R (dimensionless)."""
        return self.r / self.R

    def __repr__(self) -> str:  # pragma: no cover (cosmetic)
        return (f"TorusGeometry(alpha={self.alpha_deg:.2f}°, "
                f"R={self.R*100:.2f}cm, r={self.r*100:.2f}cm, "
                f"r/R={self.aspect_ratio:.3f}, depth={self.depth_h*100:.2f}cm)")


# ---------------------------------------------------------------------------
# Cartesian embedding helpers
# ---------------------------------------------------------------------------

def torus_cartesian(u: np.ndarray, v: np.ndarray,
                     geometry: TorusGeometry,
                     eta: np.ndarray | None = None
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Cartesian (X, Y, Z) for a (u, v) grid on the torus surface.

    Parameters
    ----------
    u : array
        Toroidal angle values (around the major axis).
    v : array
        Poloidal angle values (around the tube cross-section).
    geometry : TorusGeometry
    eta : array, optional
        Surface height perturbation η(u, v) — pushes outward along the local
        minor-radius direction. If None, returns the unperturbed torus.

    Returns
    -------
    (X, Y, Z) : tuple of arrays with same shape as u and v.
    """
    if eta is None:
        r_local = geometry.r
    else:
        r_local = geometry.r + eta
    X = (geometry.R + r_local * np.cos(v)) * np.cos(u)
    Y = (geometry.R + r_local * np.cos(v)) * np.sin(u)
    Z = r_local * np.sin(v)
    return X, Y, Z


# ---------------------------------------------------------------------------
# Eigenmode wavenumber under the flat-torus approximation
# ---------------------------------------------------------------------------

def flat_torus_wavenumber(m_u: int, m_v: int, geometry: TorusGeometry) -> float:
    """Wavenumber k for the flat-torus eigenmode (m_u, m_v).

        k² = (m_u / R)² + (m_v / r)²

    This is the limit r << R approximation. For r ~ R / 2 the approximation
    incurs O(r/R) correction (the curvature gradient on the torus surface).
    Section 4.1 of the design doc accepts this approximation; exact eigenmodes
    via Mathieu functions are queued for Phase 2 if Phase 1 results motivate it.
    """
    if geometry.r <= 0.0 or geometry.R <= 0.0:
        raise ValueError("geometry must have positive R, r")
    k_u = m_u / geometry.R
    k_v = m_v / geometry.r
    return math.sqrt(k_u ** 2 + k_v ** 2)


def alpha_from_aspect(r_over_R: float) -> float:
    """Inverse of Option A: alpha_deg = atan(1/r_over_R - 1).

    Useful for converting historical r/R defaults back to alpha.
    """
    if r_over_R <= 0.0 or r_over_R >= 1.0:
        # r > R is non-physical for a standard torus; r = R is horn limit.
        if r_over_R == 1.0:
            return 0.0
        raise ValueError("r_over_R must lie in (0, 1] for a standard torus")
    return math.degrees(math.atan(1.0 / r_over_R - 1.0))
