"""Material × wall static contact-angle table for the A5b meniscus upgrade.

This file is the **A5b Phase-2 research compilation in code form** —
the contact-angle θ_c look-up the meniscus solver consumes.

Each row gives a static contact angle θ_c (degrees) for one (liquid, wall)
pair, plus a literature-derived uncertainty band, plus a citation tag. The
schema is

    (theta_c_central_deg, theta_c_lo_deg, theta_c_hi_deg, citation_tag)

with theta_c_lo_deg, theta_c_hi_deg the published range over surface-prep /
advancing-vs-receding / measurement-technique scatter.

LOAD-BEARING NOTES (carry to manifest):

* Galinstan-on-Cu is **deliberately omitted**: liquid Ga corrodes Cu via the
  CuGa₂ / Cu₉Ga₄ intermetallic route — a static θ_c is not measurable and
  Phase-3 must refuse to emit a Galinstan-on-Cu prediction. Cross-ref
  `external_research/liquid_metal_receiver_materials_2026-05-22.md`.

* Galinstan in air is dominated by the Ga₂O₃ oxide skin; the *apparent*
  contact angle in air is history-dependent (sit-time, mechanical
  disturbance, ambient O₂). Use the N₂-glove-box rows (`galinstan_n2_*`)
  for precision predictions; report ±15-20° uncertainty for any
  air-exposed Galinstan run.

* Silicone-oil θ_c → 0° (complete wetting) on every common surface; the
  Young-Laplace BVP must clamp θ_c at a 2° floor to avoid cot(θ_c) blowup.
  Carrying a "complete-wetting clamp applied" flag in the manifest is the
  honest reporting path.

* Stainless steel comes in two flavors: 'stainless_steel' (passivated,
  typical lab, θ_c ≈ 75°) and 'stainless_steel_clean' (post-piranha,
  θ_c ≈ 35°). Pick the one matching the experimental surface prep.

REFERENCES (full list in
`architecture/instrument_upgrade_spec/phase2_research/A5b_research_meniscus_contact_line.md`):

  [1]  Adamson & Gast 1997. Physical Chemistry of Surfaces, 6th ed., Wiley.
  [2]  Henderson, D. M. & Miles, J. W. (1994). JFM 275, 285-299.
       DOI: 10.1017/S0022112094002363.
  [3]  Henderson, D. M. & Miles, J. W. (1990). JFM 213, 95-109.
       DOI: 10.1017/S0022112090002233.
  [4]  Bhushan, B. & Jung, Y. C. (2011). Prog. Mater. Sci. 56, 1-108.
       DOI: 10.1016/j.pmatsci.2010.04.003.
  [6]  Owens & Wendt (1969). J. Appl. Polym. Sci. 13, 1741-1747.
       DOI: 10.1002/app.1969.070130815.
  [7]  Mantel & Wightman (1994). Surf. Interface Anal. 21, 595-605.
       DOI: 10.1002/sia.740210902.
  [8]  Janczuk, Bialopiotrowicz & Wojcik (1989). J. Colloid Interface Sci.
       127, 59-66.
  [9]  Brochard-Wyart et al. (1991). Langmuir 7, 335-338.
       DOI: 10.1021/la00050a023.
  [11] Zisman, W. A. (1964). Contact Angle, Wettability and Adhesion, ACS,
       pp. 1-51. DOI: 10.1021/ba-1964-0043.ch001.
  [12] Mack, G. L. (1936). J. Phys. Chem. 40, 159-167.
       DOI: 10.1021/j150370a001.
  [14] Good & Ferry (1963). J. Colloid Sci. 18, 753-762.
  [15] Liu, T., Sen, P. & Kim, C.-J. (2012). J. Microelectromech. Syst. 21,
       443-450. DOI: 10.1109/JMEMS.2011.2174421.
  [16] Dickey, M. D. (2017). Adv. Mater. 29, 1606425.
       DOI: 10.1002/adma.201606425.
  [17] (Cross-reference) external_research/liquid_metal_receiver_materials_2026-05-22.md
       — Ga-Cu intermetallic corrosion documentation.
  [18] (Galinstan-on-Ni interpolation, sparse-lit flag.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Optional


# Schema row type:
#   (theta_c_central_deg, theta_c_lo_deg, theta_c_hi_deg, citation_tag)
ContactAngleRow = Tuple[float, float, float, str]


# Liquid-metal "danger list": (material_key, wall_key) combinations that are
# either documented-corrosive or have no measurable static θ_c. Phase-3
# `contact_angle_lookup` raises if a caller asks for one of these.
EXCLUDED_LIQUID_WALL_PAIRS: Dict[Tuple[str, str], str] = {
    ("galinstan", "cu"): (
        "Galinstan attacks copper via Ga-Cu intermetallics (CuGa₂, Cu₉Ga₄). "
        "Static contact angle not measurable; do NOT use Cu walls with Galinstan. "
        "Use Ni-plated Cu wall and select 'galinstan_n2' + 'ni' instead. "
        "Cross-ref: external_research/liquid_metal_receiver_materials_2026-05-22.md."
    ),
    ("galinstan_n2", "cu"): (
        "Galinstan attacks copper via Ga-Cu intermetallics (CuGa₂, Cu₉Ga₄). "
        "Static contact angle not measurable. Use Ni-plated Cu wall."
    ),
    ("galinstan_air", "cu"): (
        "Galinstan attacks copper via Ga-Cu intermetallics. Even with oxide skin, "
        "long-term reaction degrades the interface. Use Ni-plated Cu wall."
    ),
}


# Main table — keys are (liquid_key, wall_key).
#
# liquid keys: water, glycerin, silicone_oil_1cs, silicone_oil_10cs, mercury,
#   galinstan (alias for galinstan_n2), galinstan_n2 (clean, N₂ glove-box),
#   galinstan_air (apparent angle with oxide skin).
#
# wall keys: glass (alias for glass_lab), glass_clean (piranha-cleaned),
#   glass_lab (typical lab — Henderson-Miles regime), ptfe (Teflon),
#   acrylic_pmma, stainless_steel (passivated), stainless_steel_clean,
#   ni (nickel).
CONTACT_ANGLE_TABLE: Dict[Tuple[str, str], ContactAngleRow] = {
    # ---- Water (σ ≈ 72.8 mN/m at 20°C) -------------------------------------
    ("water", "glass_clean"):       (30.0,  20.0,  60.0,  "Adamson 1997 [1]"),
    ("water", "glass_lab"):         (47.0,  40.0,  58.0,  "Henderson-Miles regime [2,3]"),
    ("water", "ptfe"):              (110.0, 100.0, 115.0, "Bhushan-Jung 2011 [4]"),
    ("water", "acrylic_pmma"):      (75.0,  65.0,  80.0,  "Bhushan-Jung 2011 [4]; Owens-Wendt 1969 [6]"),
    ("water", "stainless_steel"):   (75.0,  70.0,  87.0,  "Mantel-Wightman 1994 [7]"),
    ("water", "stainless_steel_clean"):
                                    (35.0,  30.0,  55.0,  "Mantel-Wightman 1994 [7] (piranha-cleaned)"),

    # ---- Glycerin (σ ≈ 63 mN/m at 20°C) ------------------------------------
    ("glycerin", "glass"):          (15.0,   0.0,  25.0,  "Janczuk 1989 [8]"),
    ("glycerin", "glass_clean"):    (15.0,   0.0,  25.0,  "Janczuk 1989 [8]"),
    ("glycerin", "glass_lab"):      (15.0,   0.0,  25.0,  "Janczuk 1989 [8]"),
    ("glycerin", "ptfe"):           (100.0, 95.0, 105.0,  "Bhushan-Jung 2011 [4]"),
    ("glycerin", "acrylic_pmma"):   (70.0,  60.0,  80.0,  "Owens-Wendt 1969 [6]; analog of water"),
    ("glycerin", "stainless_steel"):(70.0,  60.0,  85.0,  "Mantel-Wightman 1994 [7] analog"),

    # ---- Silicone oil — COMPLETE WETTING on essentially everything --------
    # θ_c clamped to 0° here; meniscus solver applies a 2° floor to keep
    # cot(θ_c) finite and flags "complete-wetting clamp applied" in manifest.
    ("silicone_oil_1cs", "glass"):  (0.0,    0.0,   5.0,  "Zisman 1964 [11]; complete wetting"),
    ("silicone_oil_1cs", "glass_clean"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_1cs", "glass_lab"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_1cs", "ptfe"):   (0.0,    0.0,  10.0,  "Zisman 1964 [11]; one of the few liquids wetting PTFE"),
    ("silicone_oil_1cs", "acrylic_pmma"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_1cs", "stainless_steel"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_10cs", "glass"): (0.0,    0.0,   5.0,  "Zisman 1964 [11]; complete wetting"),
    ("silicone_oil_10cs", "glass_clean"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_10cs", "glass_lab"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_10cs", "ptfe"):  (0.0,    0.0,  10.0,  "Zisman 1964 [11]"),
    ("silicone_oil_10cs", "acrylic_pmma"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),
    ("silicone_oil_10cs", "stainless_steel"):
                                    (0.0,    0.0,   5.0,  "Zisman 1964 [11]"),

    # ---- Mercury (σ ≈ 487 mN/m, ρ ≈ 13.5 g/cm³) ---------------------------
    ("mercury", "glass"):           (140.0, 130.0, 148.0, "Mack 1936 [12]; canonical"),
    ("mercury", "glass_clean"):     (140.0, 130.0, 148.0, "Mack 1936 [12]"),
    ("mercury", "glass_lab"):       (140.0, 130.0, 148.0, "Mack 1936 [12]"),
    ("mercury", "ptfe"):            (150.0, 145.0, 155.0, "Good-Ferry 1963 [14]; approximate"),
    ("mercury", "stainless_steel"): (148.0, 140.0, 155.0, "extrapolation; ≈ glass; ±5°"),

    # ---- Galinstan -- ALWAYS treat as uncertain ---------------------------
    # 'galinstan' is an alias for the N₂ glove-box clean condition (the
    # cleanest single number; Liu-Sen-Kim 2012); ALSO carried explicitly.
    ("galinstan", "glass"):         (146.8, 142.0, 152.0, "Liu-Sen-Kim 2012 [15] advancing, N₂ glove-box"),
    ("galinstan_n2", "glass"):      (146.8, 142.0, 152.0, "Liu-Sen-Kim 2012 [15] advancing, <1 ppm O₂"),
    ("galinstan_n2", "glass_clean"):(146.8, 142.0, 152.0, "Liu-Sen-Kim 2012 [15]"),
    ("galinstan_n2", "glass_lab"):  (146.8, 142.0, 152.0, "Liu-Sen-Kim 2012 [15]"),
    ("galinstan_air", "glass"):     (140.0, 125.0, 155.0, "[15,16] apparent (oxide skin); ±15° "
                                                          "(history-dependent)"),
    ("galinstan_air", "glass_lab"): (140.0, 125.0, 155.0, "[15,16] apparent (oxide skin)"),
    ("galinstan", "ptfe"):          (155.0, 145.0, 165.0, "[15] Teflon-coated glass extrapolation"),
    ("galinstan_n2", "ptfe"):       (155.0, 145.0, 165.0, "[15]"),
    ("galinstan_air", "ptfe"):      (155.0, 140.0, 170.0, "[15,16] apparent angle, ±15°"),
    ("galinstan", "ni"):            (120.0, 100.0, 140.0, "INTERPOLATED [18]; sparse lit, ±20° "
                                                          "(Ga-Fe analog ≈ 130°)"),
    ("galinstan_n2", "ni"):         (120.0, 100.0, 140.0, "INTERPOLATED [18]; sparse lit"),
    ("galinstan_air", "ni"):        (115.0,  95.0, 140.0, "INTERPOLATED; reactive but slower than Cu; ±20°"),

    # Note: ("galinstan*", "cu") deliberately ABSENT — see EXCLUDED_LIQUID_WALL_PAIRS.
    # Phase-3 lookup raises if a caller asks for Galinstan-on-Cu.

    # ---- Galinstan-on-stainless_steel: SS doesn't form intermetallics
    # as readily as Cu but the Fe content does react slowly. Treat as
    # marginal — sparse lit.
    ("galinstan_n2", "stainless_steel"):
                                    (130.0, 110.0, 150.0, "EXTRAPOLATED [18]; reactive (Fe-Ga); ±20°"),
}


# Aliases — friendlier names map to the canonical keys above.
WALL_ALIASES: Dict[str, str] = {
    "glass": "glass_lab",  # default to typical lab — Henderson-Miles regime
    "pyrex": "glass_lab",
    "borosilicate": "glass_lab",
    "teflon": "ptfe",
    "pmma": "acrylic_pmma",
    "acrylic": "acrylic_pmma",
    "ss": "stainless_steel",
    "ss304": "stainless_steel",
    "ss316": "stainless_steel",
    "nickel": "ni",
}


LIQUID_ALIASES: Dict[str, str] = {
    "h2o": "water",
    "glycerol": "glycerin",
    "sio_1cs": "silicone_oil_1cs",
    "sio_10cs": "silicone_oil_10cs",
    "pdms_1cs": "silicone_oil_1cs",
    "pdms_10cs": "silicone_oil_10cs",
    "hg": "mercury",
    # Note: bare 'galinstan' is itself an alias-ish entry; we map to galinstan_n2
    # in lookup-time only if the (galinstan, wall) key misses — preserving the
    # explicit 'galinstan' rows in the main table.
}


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContactAngleEntry:
    """Resolved contact-angle lookup result."""
    theta_c_deg: float
    theta_c_lo_deg: float
    theta_c_hi_deg: float
    theta_c_uncertainty_deg: float   # half-width: (hi - lo) / 2
    citation: str
    liquid_key: str
    wall_key: str

    @property
    def theta_c_rad(self) -> float:
        return math.radians(self.theta_c_deg)


def _resolve_aliases(liquid: str, wall: str) -> Tuple[str, str]:
    L = LIQUID_ALIASES.get(liquid.lower(), liquid.lower())
    W = WALL_ALIASES.get(wall.lower(), wall.lower())
    return L, W


def contact_angle_lookup(liquid: str, wall: str) -> ContactAngleEntry:
    """Resolve (liquid, wall) → contact-angle entry with uncertainty.

    Parameters
    ----------
    liquid : str
        Liquid key. e.g. 'water', 'glycerin', 'silicone_oil_10cs', 'mercury',
        'galinstan_n2'. Aliases ('h2o', 'glycerol', 'pdms_10cs', 'hg') honored.
    wall : str
        Wall material key. e.g. 'glass_lab', 'glass_clean', 'ptfe',
        'acrylic_pmma', 'stainless_steel', 'ni'. Aliases honored.

    Returns
    -------
    ContactAngleEntry.

    Raises
    ------
    KeyError
        If the (liquid, wall) combination is not in the table — including
        the deliberately-excluded Galinstan-on-Cu case (with a helpful error
        message pointing at the corrosion documentation).
    """
    L, W = _resolve_aliases(liquid, wall)

    # Excluded-pair check first.
    if (L, W) in EXCLUDED_LIQUID_WALL_PAIRS:
        raise KeyError(
            f"({L!r}, {W!r}) is deliberately excluded from the contact-angle "
            f"table:\n  {EXCLUDED_LIQUID_WALL_PAIRS[(L, W)]}"
        )
    # Also catch the bare-liquid form 'galinstan' (alias) + cu:
    if L.startswith("galinstan") and W == "cu":
        raise KeyError(
            f"({L!r}, {W!r}) is deliberately excluded from the contact-angle "
            f"table: Galinstan attacks copper via Ga-Cu intermetallics. "
            f"Use Ni-plated Cu (wall='ni'). Cross-ref: "
            f"external_research/liquid_metal_receiver_materials_2026-05-22.md."
        )

    if (L, W) not in CONTACT_ANGLE_TABLE:
        # Try 'galinstan' → 'galinstan_n2' fallback (cleanest single number).
        if L == "galinstan" and (("galinstan_n2", W) in CONTACT_ANGLE_TABLE):
            L_use = "galinstan_n2"
        else:
            raise KeyError(
                f"No contact-angle entry for liquid={L!r}, wall={W!r}. "
                f"Available pairs: {sorted(CONTACT_ANGLE_TABLE.keys())[:15]}... "
                f"(see contact_angle_table.py)."
            )
    else:
        L_use = L

    central, lo, hi, citation = CONTACT_ANGLE_TABLE[(L_use, W)]
    uncertainty = 0.5 * (hi - lo)
    return ContactAngleEntry(
        theta_c_deg=central,
        theta_c_lo_deg=lo,
        theta_c_hi_deg=hi,
        theta_c_uncertainty_deg=uncertainty,
        citation=citation,
        liquid_key=L_use,
        wall_key=W,
    )


def galinstan_uncertainty_note() -> str:
    """Standard manifest note for any Galinstan run.

    Phase-3 should attach this string to every manifest where the liquid is
    Galinstan, in any environment.
    """
    return (
        "Galinstan contact-angle measurements are dominated by Ga₂O₃ oxide-skin "
        "state. N₂-glove-box (oxide-free) values are ±5°; air-exposed apparent "
        "angles are ±15-20°. Phase-3 reports Γ_contact predictions with explicit "
        "oxide-state sensitivity tag and refuses precision beyond ±20% for "
        "Galinstan unless the run specifies an oxide-controlled environment. "
        "Galinstan-on-Cu is deliberately omitted from the table due to documented "
        "intermetallic corrosion (CuGa₂, Cu₉Ga₄); cross-ref "
        "external_research/liquid_metal_receiver_materials_2026-05-22.md."
    )


# ---------------------------------------------------------------------------
# Hocking Λ defaults (companion to contact-angle table)
# ---------------------------------------------------------------------------

# Default capillary slip coefficient Λ (m/s) for the Hocking 1987 finite-Λ
# regime. These are the "finite-large Λ" values the spec's 'free default'
# actually means (NOT Λ→∞, which is dissipationless).
#
# References:
#   Water on glass: [Cocciaro-Faetti-Nobili 1991] JFM 231; Λ ≈ 0.05-0.5 m/s
#                   measured range; central 0.1 m/s.
#   Viscous fluid (glycerin): Λ scales roughly as 1/ν → ≲ 0.01 m/s.
#
# Two-tuple: (Lambda_central_m_s, Lambda_lo_m_s, Lambda_hi_m_s).
LAMBDA_FREE_DEFAULTS: Dict[Tuple[str, str], Tuple[float, float, float]] = {
    ("water",            "glass_lab"):       (0.10,  0.05,  0.50),
    ("water",            "glass_clean"):     (0.20,  0.05,  0.80),
    ("water",            "ptfe"):            (0.05,  0.01,  0.20),
    ("water",            "stainless_steel"): (0.08,  0.02,  0.30),
    ("glycerin",         "glass_lab"):       (0.005, 0.001, 0.020),
    ("glycerin",         "ptfe"):            (0.003, 0.001, 0.010),
    ("silicone_oil_1cs", "glass_lab"):       (0.05,  0.01,  0.20),
    ("silicone_oil_10cs","glass_lab"):       (0.01,  0.002, 0.05),
    ("mercury",          "glass"):           (0.10,  0.03,  0.50),
    ("mercury",          "ptfe"):            (0.10,  0.03,  0.50),
    ("galinstan_n2",     "glass"):           (0.05,  0.01,  0.20),
    ("galinstan_n2",     "ptfe"):            (0.05,  0.01,  0.20),
    ("galinstan_n2",     "ni"):              (0.05,  0.01,  0.20),
}


def lambda_lookup(liquid: str, wall: str,
                  default: float = 0.10) -> Tuple[float, float, float, str]:
    """Look up the default capillary slip coefficient Λ for (liquid, wall).

    Returns (Lambda_central, Lambda_lo, Lambda_hi, source_tag). When the pair
    is not in LAMBDA_FREE_DEFAULTS, returns the `default` triplet with a
    "fallback" source tag.

    The default of 0.1 m/s is the spec's recommended clean-water-on-glass
    value (Cocciaro-Faetti-Nobili 1991 central). For any liquid/wall not in
    LAMBDA_FREE_DEFAULTS, treat the result as a placeholder and run a
    sensitivity sweep over Λ ∈ [0.01, 1.0] m/s as part of the validation.
    """
    L, W = _resolve_aliases(liquid, wall)
    if (L, W) in LAMBDA_FREE_DEFAULTS:
        c, lo, hi = LAMBDA_FREE_DEFAULTS[(L, W)]
        return c, lo, hi, f"[Cocciaro 1991 family lookup; ({L!r},{W!r})]"
    return default, default * 0.1, default * 5.0, (
        f"fallback default ({default} m/s) — no Cocciaro 1991 entry "
        f"for ({L!r},{W!r}); run Λ-sweep ∈ [{default*0.1},{default*5}] m/s "
        f"to bound uncertainty."
    )
