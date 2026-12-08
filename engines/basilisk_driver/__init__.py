"""BASILISK driver for full nonlinear free-surface Navier–Stokes Faraday cases.

Phase 3a of the A4 instrument upgrade pipeline (cymatics scientific-instrument
upgrades). This sub-package emits BASILISK ``.c`` source from Python config
dataclasses, compiles via ``qcc``, and runs the resulting binary.

See ``INSTALL.md`` for the BASILISK install procedure verified on BOX-1
(Hetzner, 8 cores, Ubuntu 24.04). See ``run_faraday.py`` for the driver.

Phase 3b (sibling agent) will add the observable extractor and anchor-case
validation. This package's contract:

    MaterialProps + VesselGeometry + DriveSpec + RunParams
        -> .c source
        -> qcc compile
        -> binary run
        -> {bin_path, output_dir, stdout_path, manifest_path}

Anchor papers (Phase 2 research note):
- Périnet, Juric & Tuckerman 2009, J. Fluid Mech. 635, 1–26.
- Westra, Binks & van de Water 2003, J. Fluid Mech. 496, 1–32.
- Edwards & Fauve 1994, J. Fluid Mech. 278, 123–148.
"""

from .run_faraday import (
    BasiliskRunParams,
    BasiliskRunResult,
    emit_faraday_c_source,
    compile_basilisk,
    run_basilisk,
    drive_faraday,
)

__all__ = [
    "BasiliskRunParams",
    "BasiliskRunResult",
    "emit_faraday_c_source",
    "compile_basilisk",
    "run_basilisk",
    "drive_faraday",
]
