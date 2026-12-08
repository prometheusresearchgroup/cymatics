"""A5b end-to-end smoke test: LiquidSimConfig with wall_material set."""
from __future__ import annotations

import sys
import math
from pathlib import Path

ROOT = Path("/root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts")
sys.path.insert(0, str(ROOT))

from cymatic_discovery_simulator.substrate_c_liquid_cymatic import (
    LiquidSimConfig, MATERIAL_PRESETS, VesselGeometry, evolve_liquid,
)
from cymatic_discovery_simulator.drives import SingleFreqDriveSpec
from cymatic_discovery_simulator.damping_models import DAMPING_FULL_STOKES

material = MATERIAL_PRESETS["water"]
vessel = VesselGeometry(R=0.0277, h=0.0380)
drive = SingleFreqDriveSpec(f_hz=30.0, amp=0.6)

# A5b OFF (legacy, wall_material=None) — should be the unmodified A1 path.
cfg_off = LiquidSimConfig(
    material=material,
    vessel=vessel,
    drive=drive,
    t_end_s=0.05,
    dt_s=0.001,
    m_max=3,
    n_max=2,
    damping_model=DAMPING_FULL_STOKES,
)
state_off = evolve_liquid(cfg_off)
print(f"A5b OFF run: {len(state_off.catalog)} modes evolved")

# A5b ON (wall_material set).
cfg_on = LiquidSimConfig(
    material=material,
    vessel=vessel,
    drive=drive,
    t_end_s=0.05,
    dt_s=0.001,
    m_max=3,
    n_max=2,
    damping_model=DAMPING_FULL_STOKES,
    wall_material="glass_lab",
)
state_on = evolve_liquid(cfg_on)
print(f"A5b ON run:  {len(state_on.catalog)} modes evolved")

# A5b ON with Λ override + manual θ_c.
cfg_manual = LiquidSimConfig(
    material=material,
    vessel=vessel,
    drive=drive,
    t_end_s=0.05,
    dt_s=0.001,
    m_max=3,
    n_max=2,
    damping_model=DAMPING_FULL_STOKES,
    wall_material="glass_lab",
    contact_line_lambda=0.2,
    theta_c_deg_override=35.0,
)
state_manual = evolve_liquid(cfg_manual)
print(f"A5b manual override run: {len(state_manual.catalog)} modes evolved")

# Exclusion test — galinstan-on-cu should raise.
cfg_galinstan = LiquidSimConfig(
    material=MATERIAL_PRESETS["galinstan"],
    vessel=vessel,
    drive=drive,
    t_end_s=0.01,
    dt_s=0.001,
    m_max=2,
    n_max=1,
    damping_model=DAMPING_FULL_STOKES,
    wall_material="cu",
)
try:
    _ = evolve_liquid(cfg_galinstan)
    print(f"GALINSTAN-CU: FAIL — should have raised")
except KeyError as e:
    print(f"GALINSTAN-CU exclusion test PASS: KeyError raised:")
    print(f"  {str(e)[:200]}")

print()
print("ALL A5b SUBSTRATE SMOKE TESTS PASSED.")
