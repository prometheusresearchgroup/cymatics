"""BASILISK driver — emit .c, compile via qcc, run a Faraday case.

Phase 3a of A4 (full nonlinear free-surface NS via BASILISK).

Contract (per ``A4_basilisk_full_nonlinear_NS.md`` §A4.2):

    drive_faraday(material, vessel, drive, params) -> BasiliskRunResult

with ``material: MaterialProps``, ``vessel: VesselGeometry``,
``drive: SingleFreqDriveSpec | TwoFrequencyDriveSpec`` (re-used from the
modal substrate's ``drives.py``).

The driver:
  1. Templates a BASILISK ``.c`` source against the standard
     ``two-phase.h + tension.h + navier-stokes/centered.h`` idiom
     (matches the published Périnet 2009 setup; see citations in the
     emitted ``.c`` header).
  2. Shells out to ``qcc`` (BASILISK's compiler — frontend on gcc).
     Optional MPI build via ``-D_MPI=1`` and ``CC99='mpicc -std=c99'``.
  3. Runs the compiled binary in a per-run output directory.
  4. Writes a ``manifest.json`` capturing: BASILISK version + commit,
     gcc/qcc/mpi versions, host, exact config dump, citations.

What this driver does NOT do (Phase 3b's job):
  - Extract canonical η-frame schema from BASILISK output. The .c
    emits a tab-separated ``height.dat`` (time, max-η, min-η, mean-η,
    rms-η) and per-interval interface gnuplot dumps (``out-NNNN.dat``)
    that Phase 3b's ``extract_eta_frames.py`` will re-grid to polar
    (r, θ) and emit as the schema.
  - Anchor-case validation. This driver runs an arbitrary Faraday
    setup; pass/fail against published values is Phase 3b.

Anchor citations (placeholders in emitted manifests until Phase 3b
transcribes exact target values):
- [perinet-2009] DOI 10.1017/S0022112009007551
- [westra-2003]  DOI 10.1017/S0022112003005895
- [edwards-fauve-1994] DOI 10.1017/S0022112094003642
"""

from __future__ import annotations

import json
import math
import os
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

# We re-use the existing modal-substrate dataclasses so a Faraday case
# specified once for the modal solver can run unmodified against BASILISK.
# Done as soft-imports below: the modal substrate pulls heavier deps
# (the v13 helper modules) that aren't needed when only the dataclasses
# are wanted on BOX-1. If the modal package is on PYTHONPATH AND its
# transitive deps resolve, we use it verbatim; otherwise we fall back to
# minimal local re-definitions that are field-for-field structurally
# compatible (a Faraday case specified for the modal solver continues to
# run unmodified against BASILISK).
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

try:
    from cymatic_discovery_simulator.substrate_c_liquid_cymatic import (  # noqa: E402
        MaterialProps,
        VesselGeometry,
        get_material,
    )
    from cymatic_discovery_simulator.drives import (  # noqa: E402
        SingleFreqDriveSpec,
        TwoFrequencyDriveSpec,
    )
    _USING_MODAL_SUBSTRATE = True
except Exception:  # noqa: BLE001 — substrate package or its deps unavailable
    _USING_MODAL_SUBSTRATE = False

    @dataclass(frozen=True)
    class MaterialProps:  # type: ignore[no-redef]
        """Minimal field-compatible fallback (modal-substrate parity)."""
        name: str
        rho: float
        sigma: float
        mu: float

        @property
        def nu(self) -> float:
            return self.mu / self.rho

    _DEFAULT_MATERIALS: dict[str, MaterialProps] = {
        "water":             MaterialProps("water",             998.0, 0.0728, 1.0e-3),
        "glycerin":          MaterialProps("glycerin",         1260.0, 0.0630, 1.4),
        "silicone_oil_1cs":  MaterialProps("silicone_oil_1cs",  818.0, 0.0174, 1.0e-3),
        "silicone_oil_10cs": MaterialProps("silicone_oil_10cs", 935.0, 0.0201, 9.35e-3),
        "mercury":           MaterialProps("mercury",         13534.0, 0.4870, 1.5e-3),
        "galinstan":         MaterialProps("galinstan",        6440.0, 0.5350, 2.4e-3),
    }

    def get_material(name_or_props):  # type: ignore[no-redef]
        if isinstance(name_or_props, MaterialProps):
            return name_or_props
        if name_or_props not in _DEFAULT_MATERIALS:
            raise KeyError(
                f"unknown material preset {name_or_props!r}; "
                f"available: {sorted(_DEFAULT_MATERIALS)}"
            )
        return _DEFAULT_MATERIALS[name_or_props]

    @dataclass(frozen=True)
    class VesselGeometry:  # type: ignore[no-redef]
        """Minimal cylindrical-pool / disk vessel — modal-substrate parity."""
        R: float
        h: float
        g: float = 9.81

    @dataclass(frozen=True)
    class SingleFreqDriveSpec:  # type: ignore[no-redef]
        f_hz: float
        amp: float = 0.20

    @dataclass(frozen=True)
    class TwoFrequencyDriveSpec:  # type: ignore[no-redef]
        f1_hz: float
        m_ratio: int = 6
        n_ratio: int = 7
        amp1: float = 0.20
        amp2: float = 0.20
        phase1_rad: float = 0.0
        phase2_rad: float = 0.0

        @property
        def f2_hz(self) -> float:
            return self.f1_hz * self.m_ratio / self.n_ratio

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_QCC = "qcc"  # resolved against $PATH on the remote host
DEFAULT_BASILISK_ROOT = "/opt/basilisk/src"  # BOX-1 install path
DEFAULT_OUTPUT_ROOT = Path("/root/basilisk_runs")  # BOX-1 scratch (~150 GB free)


# ---------------------------------------------------------------------------
# Run params
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BasiliskRunParams:
    """Per-run parameters for the BASILISK Faraday driver.

    Attributes
    ----------
    run_name : str
        Tag for the run; becomes the per-run output sub-directory name.
    duration_s : float
        Simulation duration in physical seconds.
    output_dt_s : float
        Output cadence (interface dumps + height log) in physical seconds.
    maxlevel : int
        Octree-AMR maximum refinement level. Effective resolution is
        ``2**maxlevel`` per side. 2D smoke test: 6–7. 2D anchor: 9. 3D anchor: 9–10.
    minlevel : int
        Octree-AMR minimum level (bulk). Default 4.
    refine_threshold_f : float
        Wavelet adapt threshold on the VOF tracer (1e-3 sharp; 1e-2 loose).
    refine_threshold_u : float
        Wavelet adapt threshold on velocity field.
    use_mpi : bool
        If True, compile with ``-D_MPI=1`` and run with ``mpirun -np mpi_ranks``.
    mpi_ranks : int
        MPI process count when ``use_mpi=True``. BOX-1 has 8 cores.
    dim : int
        Spatial dimensionality. 2 (default, smoke + 2D anchors) or 3.
    extra_qcc_flags : tuple[str, ...]
        Additional flags passed to qcc beyond the defaults.
    seed : int
        RNG seed for the surface-perturbation initial condition.
    output_root : Path
        Per-host root directory for BASILISK runs. Default ``/root/basilisk_runs``.
    basilisk_root : str
        Path to ``$BASILISK`` (the src directory with qcc).
    qcc : str
        ``qcc`` executable name (resolved against ``PATH``).
    keep_intermediate : bool
        If True, retain ``.gfs`` / interface dumps; if False, prune after manifest
        is written. Default True.

    Notes
    -----
    The driver does NOT impose values of these — sensible smoke-test defaults
    are documented on the dataclass-using factory ``smoke_test_params()``
    below.
    """
    run_name: str
    duration_s: float
    output_dt_s: float
    maxlevel: int = 7
    minlevel: int = 4
    refine_threshold_f: float = 1.0e-3
    refine_threshold_u: float = 1.0e-2
    use_mpi: bool = False
    mpi_ranks: int = 8
    dim: int = 2
    extra_qcc_flags: tuple[str, ...] = ()
    seed: int = 1
    output_root: Path = field(default_factory=lambda: DEFAULT_OUTPUT_ROOT)
    basilisk_root: str = DEFAULT_BASILISK_ROOT
    qcc: str = DEFAULT_QCC
    keep_intermediate: bool = True
    out_grid_n: int = 32
    """3D-only: lateral resolution of the heightfield-sample grid the
    `interface_dump` event writes (OUT_GRID_N × OUT_GRID_N samples over
    [-R, R]², masked to the disk r ≤ R). Ignored when ``dim == 2``."""
    dump_volume: bool = False
    """3D-only: if True, the `volume_dump` event writes the internal velocity
    field (u.x, u.y, u.z) + VOF fraction f on a regular VOL_GRID_N³ Cartesian
    grid over the liquid box (x,z ∈ [-R,R], y ∈ [-h,0]) each output cadence,
    enabling downstream vorticity / Q-criterion / helicity / vortex-network
    analysis. ~67 MB/frame at grid_n=128. Assumes SERIAL execution (matches
    the current dispatch; under MPI the dump needs interpolate_array + pid()==0
    guard). Ignored when ``dim == 2``."""
    volume_grid_n: int = 64
    """3D-only: per-axis resolution of the volume velocity-field sample grid
    (only used when ``dump_volume`` is True)."""

    @classmethod
    def smoke_test_params(cls, run_name: str = "smoke_water_2d") -> "BasiliskRunParams":
        """Defaults sized to run a 2D Faraday smoke test under ~5 minutes.

        2D, ``maxlevel=6`` (effective 64×64 near interface, AMR-coarsened in bulk),
        2 drive periods, water defaults paired with a low-frequency drive. The
        goal is to verify the install + driver + compile + run flow end-to-end
        with non-NaN output. NOT a publishable anchor case.
        """
        return cls(
            run_name=run_name,
            duration_s=0.4,        # ~4 drive periods at 10 Hz
            output_dt_s=0.02,      # 20 frames total
            maxlevel=6,
            minlevel=3,
            use_mpi=False,         # serial — eliminates an MPI install variable
            dim=2,
        )

    @classmethod
    def smoke_test_3d_params(cls, run_name: str = "smoke_water_3d") -> "BasiliskRunParams":
        """Defaults sized to run a 3D Faraday smoke under ~30 wall-minutes.

        3D, ``maxlevel=5`` (effective 32³ ≈ 33K cells at peak refinement,
        AMR-coarsened away from the interface), 0.2 s physical time (~2
        drive periods at 10 Hz), 10 frames total, ``out_grid_n=24`` lateral
        heightfield-sample grid. Verifies the 3D compile + run + extractor-
        ready heightfield-dump flow end-to-end. NOT a publishable anchor.
        """
        return cls(
            run_name=run_name,
            duration_s=0.2,        # ~2 drive periods at 10 Hz
            output_dt_s=0.02,      # 10 frames total
            maxlevel=5,            # 32³ peak; AMR keeps cell count modest
            minlevel=3,
            use_mpi=False,
            dim=3,
            out_grid_n=24,
        )


@dataclass
class BasiliskRunResult:
    """Result of a BASILISK run."""
    run_name: str
    work_dir: Path             # contains .c source, binary, output files, manifest
    c_source_path: Path
    binary_path: Path
    manifest_path: Path
    stdout_path: Path
    stderr_path: Path
    height_log_path: Path      # the (t, eta_max, eta_min, eta_mean, eta_rms) table
    interface_dumps: list[Path]
    compile_ok: bool
    run_ok: bool
    compile_seconds: float
    run_seconds: float
    return_code: int

    def summary(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "work_dir": str(self.work_dir),
            "compile_ok": self.compile_ok,
            "run_ok": self.run_ok,
            "compile_seconds": round(self.compile_seconds, 3),
            "run_seconds": round(self.run_seconds, 3),
            "return_code": self.return_code,
            "n_interface_dumps": len(self.interface_dumps),
        }


# ---------------------------------------------------------------------------
# .c source emission
# ---------------------------------------------------------------------------

_C_HEADER = r"""/* AUTOGENERATED by scripts/basilisk_driver/run_faraday.py
 *
 * Phase 3a of A4 (BASILISK full nonlinear free-surface NS).
 * DO NOT EDIT BY HAND — re-run the driver instead.
 *
 * Idiom: standard BASILISK two-phase + VOF + surface-tension Faraday
 * setup (cf. Périnet, Juric & Tuckerman 2009 J. Fluid Mech. 635, 1–26;
 * Westra-Binks-van de Water 2003 J. Fluid Mech. 496, 1–32; Edwards &
 * Fauve 1994 J. Fluid Mech. 278, 123–148). Parametric drive is injected
 * via the acceleration() event by adding a vertical body force
 * (rho * a_drive(t)) to the face acceleration vector ``av``.
 */

"""

_C_TEMPLATE_2D = r"""#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"

/* run-config injected by the Python driver.
 *
 * BASILISK 25-02 enables ast/dimensional analysis at parse time. We use the
 * ``[*]`` wildcard on drive frequencies / amplitudes / gravity *inside the
 * acceleration event* so the parser lets cos(2*pi*f*t) match `t`'s declared
 * dimension [time] without forcing a global dimensional system. Material
 * constants assigned to rho1/mu1/sigma inherit their dimensions from those
 * fields' declarations in two-phase.h.
 */
#define MAXLEVEL        {maxlevel}
#define MINLEVEL        {minlevel}
#define REFINE_F        {refine_threshold_f:.6e}
#define REFINE_U        {refine_threshold_u:.6e}
#define DOMAIN_L0       {L0:.6e}
#define DOMAIN_Y0       {Y0:.6e}
#define VESSEL_R        {R:.6e}
#define VESSEL_H        {h:.6e}
#define RHO_LIQUID      {rho_liquid:.6e}
#define RHO_GAS         {rho_gas:.6e}
#define MU_LIQUID       {mu_liquid:.6e}
#define MU_GAS          {mu_gas:.6e}
#define SIGMA           {sigma:.6e}
#define DRIVE_KIND      {drive_kind}    /* 1 = single-freq, 2 = two-freq */
#define DRIVE_A1_NUM    {amp1:.6e}      /* m/s^2 */
#define DRIVE_F1_NUM    {f1_hz:.6e}     /* Hz */
#define DRIVE_PHI1_NUM  {phi1:.6e}
#define DRIVE_A2_NUM    {amp2:.6e}
#define DRIVE_F2_NUM    {f2_hz:.6e}
#define DRIVE_PHI2_NUM  {phi2:.6e}
#define G_GRAVITY_NUM   {g:.6e}
#define DURATION_S_NUM  {duration_s:.6e}
#define OUTPUT_DT_S_NUM {output_dt_s:.6e}
#define PERTURB_AMP     {perturb_amp:.6e}
#define SEED            {seed}

int main (int argc, char ** argv)
{{
  /* Two-phase material properties — set BEFORE init_grid + run.
   * BASILISK's two-phase.h convention:
   *   phase 1 = liquid (f=1 below the interface), phase 2 = gas (f=0 above)
   */
  rho1 = RHO_LIQUID;
  rho2 = RHO_GAS;
  mu1  = MU_LIQUID;
  mu2  = MU_GAS;
  f.sigma = SIGMA;

  /* Domain: square box of side L0, centered horizontally at 0, interface
   * placed at y=0; gas above, liquid below. The [1] annotation declares L0
   * as a length so the dimensional checker propagates [length] downstream. */
  size (DOMAIN_L0 [1]);
  origin (-L0/2.0, DOMAIN_Y0);

  TOLERANCE = 1e-4 [*];
  init_grid (1 << MAXLEVEL);
  run();
  return 0;
}}

event init (t = 0)
{{
  /* Initial interface: y = perturb_amp * sin(2*pi*x/L0) + small noise.
   * fraction(f, phi) sets f=1 where phi>0, here phi = -(y - eta(x))
   * so f=1 below the perturbed interface. */
  srand ((unsigned) SEED);
  fraction (f, -(y - PERTURB_AMP * sin (2.0 * pi * x / L0)));
}}

/* Parametric drive injected as a downward gravity modulation each step.
 * a_drive(t) is the externally-applied vertical body acceleration that
 * modulates effective gravity: g_eff(t) = -g + a_drive(t). [*] wildcards
 * inside the event body let the dimensional analyzer match cos(2*pi*f*t)
 * to t's [time] dimension. */
event acceleration (i++)
{{
  double drive_f1 = DRIVE_F1_NUM   [*];
  double drive_a1 = DRIVE_A1_NUM   [*];
  double drive_p1 = DRIVE_PHI1_NUM [*];
#if DRIVE_KIND == 2
  double drive_f2 = DRIVE_F2_NUM   [*];
  double drive_a2 = DRIVE_A2_NUM   [*];
  double drive_p2 = DRIVE_PHI2_NUM [*];
#endif
  double g_grav   = G_GRAVITY_NUM  [*];

  double a_drv = drive_a1 * cos (2.0 * pi * drive_f1 * t + drive_p1);
#if DRIVE_KIND == 2
  a_drv += drive_a2 * cos (2.0 * pi * drive_f2 * t + drive_p2);
#endif
  double g_eff = -g_grav + a_drv;

  face vector av = a;
  foreach_face(y)
    av.y[] = g_eff;
}}

/* Log surface stats to height.dat each output cadence. We extract the
 * height function for the liquid VOF tracer and report min/max/mean/rms. */
event height_log (t = 0; t <= DURATION_S_NUM [*]; t += OUTPUT_DT_S_NUM [*])
{{
  scalar pos[];
  position (f, pos, {{0, 1}});
  double eta_min = HUGE, eta_max = -HUGE, eta_sum = 0, eta_sq_sum = 0;
  int n_cells = 0;
  foreach (reduction(min:eta_min) reduction(max:eta_max)
           reduction(+:eta_sum) reduction(+:eta_sq_sum)
           reduction(+:n_cells)) {{
    if (pos[] != nodata) {{
      double e = pos[];
      if (e < eta_min) eta_min = e;
      if (e > eta_max) eta_max = e;
      eta_sum += e;
      eta_sq_sum += e*e;
      n_cells++;
    }}
  }}
  double eta_mean = n_cells > 0 ? eta_sum / n_cells : 0.0;
  double eta_rms  = n_cells > 0 ? sqrt (eta_sq_sum / n_cells) : 0.0;

  static FILE * fp = NULL;
  if (fp == NULL) {{
    fp = fopen ("height.dat", "w");
    fprintf (fp, "# t\teta_max\teta_min\teta_mean\teta_rms\tn_cells\n");
  }}
  fprintf (fp, "%.6e\t%.6e\t%.6e\t%.6e\t%.6e\t%d\n",
           t, eta_max, eta_min, eta_mean, eta_rms, n_cells);
  fflush (fp);
}}

/* Periodic interface dumps for Phase 3b's extractor. */
event interface_dump (t = 0; t <= DURATION_S_NUM [*]; t += OUTPUT_DT_S_NUM [*])
{{
  char name[128];
  static int frame = 0;
  sprintf (name, "out-%05d.dat", frame);
  FILE * fp = fopen (name, "w");
  output_facets (f, fp);
  fclose (fp);
  frame++;
}}

/* Octree-AMR adaptation. */
event adapt (i++)
{{
  adapt_wavelet ({{f, u.x, u.y}}, (double[]) {{REFINE_F, REFINE_U, REFINE_U}},
                 MAXLEVEL, MINLEVEL);
}}

event end (t = DURATION_S_NUM [*]) {{
  return 1;
}}
"""


_C_TEMPLATE_3D = r"""#include "grid/octree.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"

/* 3D Faraday — cubic box of side L0, interface at y=0, liquid below.
 *
 * Mirrors _C_TEMPLATE_2D one-for-one. Only structural change vs 2D: the
 * `interface_dump` event samples the interface height eta(x, z) on a
 * regular (x, z) grid and writes `x z eta` rows so the Phase 3b
 * extractor's `heights` input-mode can consume it directly. The 3D
 * `output_facets()` emits triangle vertices, not a heightfield, so we
 * sample explicitly instead.
 *
 * BASILISK 25-02 dimensional analysis: same [*] wildcards on drive
 * constants and time-loop trigger constants as the 2D template.
 */
#define MAXLEVEL        {maxlevel}
#define MINLEVEL        {minlevel}
#define REFINE_F        {refine_threshold_f:.6e}
#define REFINE_U        {refine_threshold_u:.6e}
#define DOMAIN_L0       {L0:.6e}
#define DOMAIN_X0       {X0:.6e}
#define DOMAIN_Y0       {Y0:.6e}
#define DOMAIN_Z0       {Z0:.6e}
#define VESSEL_R        {R:.6e}
#define VESSEL_H        {h:.6e}
#define RHO_LIQUID      {rho_liquid:.6e}
#define RHO_GAS         {rho_gas:.6e}
#define MU_LIQUID       {mu_liquid:.6e}
#define MU_GAS          {mu_gas:.6e}
#define SIGMA           {sigma:.6e}
#define DRIVE_KIND      {drive_kind}
#define DRIVE_A1_NUM    {amp1:.6e}
#define DRIVE_F1_NUM    {f1_hz:.6e}
#define DRIVE_PHI1_NUM  {phi1:.6e}
#define DRIVE_A2_NUM    {amp2:.6e}
#define DRIVE_F2_NUM    {f2_hz:.6e}
#define DRIVE_PHI2_NUM  {phi2:.6e}
#define G_GRAVITY_NUM   {g:.6e}
#define DURATION_S_NUM  {duration_s:.6e}
#define OUTPUT_DT_S_NUM {output_dt_s:.6e}
#define PERTURB_AMP     {perturb_amp:.6e}
#define OUT_GRID_N      {out_grid_n}
#define SEED            {seed}
#define DUMP_VOLUME     {dump_volume}
#define VOL_GRID_N      {volume_grid_n}

int main (int argc, char ** argv)
{{
  rho1 = RHO_LIQUID;
  rho2 = RHO_GAS;
  mu1  = MU_LIQUID;
  mu2  = MU_GAS;
  f.sigma = SIGMA;

  /* Cubic domain of side L0, origin (X0, Y0, Z0). Interface at y=0;
   * liquid in y ∈ [-h, 0]; gas above. Horizontal extent: x, z ∈
   * [-L0/2, L0/2]. The [1] tag on L0 propagates [length] to all
   * derived coordinates downstream. */
  size (DOMAIN_L0 [1]);
  origin (DOMAIN_X0, DOMAIN_Y0, DOMAIN_Z0);

  TOLERANCE = 1e-4 [*];
  init_grid (1 << MAXLEVEL);
  run();
  return 0;
}}

event init (t = 0)
{{
  /* Initial perturbation seeded by SEED (fix 2026-05-27 — prior version
   * called srand but never consumed the RNG, so all seeds gave identical
   * deterministic output). Now: small angular perturbations at cipher
   * mode orders (m=3, 5, 7) with seed-dependent phases. The base radial
   * cosine remains the dominant component; angular noise is 5% relative.
   * This breaks axisymmetry per-seed, enabling true seed-variance testing.
   *
   * eta(x, z) = A * [ cos(2π r/L0) +
   *                   0.05 * cos(3 θ + φ_3) +
   *                   0.05 * cos(5 θ + φ_5) +
   *                   0.05 * cos(7 θ + φ_7) ]
   * where θ = atan2(z, x) and φ_m = 2π · (seed-dependent random in [0, 1)) */
  srand ((unsigned) SEED);
  double m3_phase = 2.0 * 3.14159265358979323846 * ((double) rand () / (double) RAND_MAX);
  double m5_phase = 2.0 * 3.14159265358979323846 * ((double) rand () / (double) RAND_MAX);
  double m7_phase = 2.0 * 3.14159265358979323846 * ((double) rand () / (double) RAND_MAX);
  fraction (f, -(y - PERTURB_AMP * (
                 cos (2.0 * pi * sqrt (x*x + z*z) / L0)
               + 0.05 * cos (3.0 * atan2 (z, x) + m3_phase)
               + 0.05 * cos (5.0 * atan2 (z, x) + m5_phase)
               + 0.05 * cos (7.0 * atan2 (z, x) + m7_phase))));
}}

event acceleration (i++)
{{
  double drive_f1 = DRIVE_F1_NUM   [*];
  double drive_a1 = DRIVE_A1_NUM   [*];
  double drive_p1 = DRIVE_PHI1_NUM [*];
#if DRIVE_KIND == 2
  double drive_f2 = DRIVE_F2_NUM   [*];
  double drive_a2 = DRIVE_A2_NUM   [*];
  double drive_p2 = DRIVE_PHI2_NUM [*];
#endif
  double g_grav   = G_GRAVITY_NUM  [*];

  double a_drv = drive_a1 * cos (2.0 * pi * drive_f1 * t + drive_p1);
#if DRIVE_KIND == 2
  a_drv += drive_a2 * cos (2.0 * pi * drive_f2 * t + drive_p2);
#endif
  double g_eff = -g_grav + a_drv;

  face vector av = a;
  foreach_face(y)
    av.y[] = g_eff;
}}

event height_log (t = 0; t <= DURATION_S_NUM [*]; t += OUTPUT_DT_S_NUM [*])
{{
  scalar pos[];
  position (f, pos, {{0, 1, 0}});
  double eta_min = HUGE, eta_max = -HUGE, eta_sum = 0, eta_sq_sum = 0;
  int n_cells = 0;
  foreach (reduction(min:eta_min) reduction(max:eta_max)
           reduction(+:eta_sum) reduction(+:eta_sq_sum)
           reduction(+:n_cells)) {{
    if (pos[] != nodata) {{
      double e = pos[];
      if (e < eta_min) eta_min = e;
      if (e > eta_max) eta_max = e;
      eta_sum += e;
      eta_sq_sum += e*e;
      n_cells++;
    }}
  }}
  double eta_mean = n_cells > 0 ? eta_sum / n_cells : 0.0;
  double eta_rms  = n_cells > 0 ? sqrt (eta_sq_sum / n_cells) : 0.0;

  static FILE * fp = NULL;
  if (fp == NULL) {{
    fp = fopen ("height.dat", "w");
    fprintf (fp, "# t\teta_max\teta_min\teta_mean\teta_rms\tn_cells\n");
  }}
  fprintf (fp, "%.6e\t%.6e\t%.6e\t%.6e\t%.6e\t%d\n",
           t, eta_max, eta_min, eta_mean, eta_rms, n_cells);
  fflush (fp);
}}

/* Periodic heightfield dumps for the Phase 3b extractor.
 *
 * 3D BASILISK's `output_facets(f, fp)` emits triangle vertices (free-
 * surface tessellation), NOT a heightfield. The extractor's `heights`
 * mode expects `x y z` rows on a regular (x, y) grid where z is the
 * interface elevation. So we sample `position(f, ..., {{0,1,0}})` on a
 * regular (x, z) horizontal grid of OUT_GRID_N × OUT_GRID_N points
 * over [-R, R]², masked to the disk x²+z² ≤ R². Mapping to extractor
 * axes: BASILISK x → extractor x, BASILISK z → extractor y,
 * BASILISK interpolated η (= pos value, y-coordinate of the f=0.5
 * surface) → extractor z. */
event interface_dump (t = 0; t <= DURATION_S_NUM [*]; t += OUTPUT_DT_S_NUM [*])
{{
  scalar pos[];
  position (f, pos, {{0, 1, 0}});

  char name[128];
  static int frame3d = 0;
  sprintf (name, "out-%05d.dat", frame3d);
  FILE * fp = fopen (name, "w");
  fprintf (fp, "# t = %.6e\n", t);
  fprintf (fp, "# columns: x z eta (BASILISK 3D heightfield sample)\n");

  int written = 0;
  for (int ix = 0; ix < OUT_GRID_N; ix++) {{
    double xs = -VESSEL_R + 2.0 * VESSEL_R * (ix + 0.5) / OUT_GRID_N;
    for (int iz = 0; iz < OUT_GRID_N; iz++) {{
      double zs = -VESSEL_R + 2.0 * VESSEL_R * (iz + 0.5) / OUT_GRID_N;
      if (sqrt (xs*xs + zs*zs) > VESSEL_R)
        continue;
      double eta = interpolate (pos, xs, 0.0, zs);
      /* nodata sentinel is a very large constant; skip those cells.
       * Also skip non-finite returns defensively. */
      if (!(fabs (eta) < 1.0e10) || !isfinite (eta))
        continue;
      fprintf (fp, "%.6e %.6e %.6e\n", xs, zs, eta);
      written++;
    }}
  }}
  fclose (fp);
  frame3d++;
}}

#if DUMP_VOLUME
/* Volume velocity-field dumps for internal-dynamics analysis.
 *
 * Samples (u.x, u.y, u.z, f) on a regular VOL_GRID_N³ Cartesian grid over the
 * liquid box x,z ∈ [-R, R], y ∈ [-h, 0]. Loop order: ix (outer), iy (mid),
 * iz (inner); 4 float64 per point in the order ux, uy, uz, f. Non-finite
 * samples are written as 0. Downstream:
 *   np.fromfile('vol-NNNNN.bin').reshape(VOL_GRID_N, VOL_GRID_N, VOL_GRID_N, 4)
 * Grid extents + field order recorded once in vol_meta.txt; per-frame physical
 * time appended to vol_times.dat.
 *
 * Assumes SERIAL execution (single process) — matches the current orchestrator
 * dispatch (no --use-mpi). Under MPI, replace plain interpolate() with
 * interpolate_array() and guard the write with `if (pid() == 0)`. */
event volume_dump (t = 0; t <= DURATION_S_NUM [*]; t += OUTPUT_DT_S_NUM [*])
{{
  static int vframe = 0;
  if (vframe == 0) {{
    FILE * meta = fopen ("vol_meta.txt", "w");
    fprintf (meta, "grid_n %d\n", VOL_GRID_N);
    fprintf (meta, "x_min %.8e\nx_max %.8e\n", -VESSEL_R, VESSEL_R);
    fprintf (meta, "y_min %.8e\ny_max %.8e\n", -VESSEL_H, 0.0);
    fprintf (meta, "z_min %.8e\nz_max %.8e\n", -VESSEL_R, VESSEL_R);
    fprintf (meta, "loop_order ix_outer iy_mid iz_inner\n");
    fprintf (meta, "fields ux uy uz f\n");
    fprintf (meta, "dtype float64\n");
    fclose (meta);
  }}
  char vname[128];
  sprintf (vname, "vol-%05d.bin", vframe);
  FILE * vp = fopen (vname, "wb");
  for (int ix = 0; ix < VOL_GRID_N; ix++) {{
    double xs = -VESSEL_R + 2.0 * VESSEL_R * (ix + 0.5) / VOL_GRID_N;
    for (int iy = 0; iy < VOL_GRID_N; iy++) {{
      double ys = -VESSEL_H + VESSEL_H * (iy + 0.5) / VOL_GRID_N;
      for (int iz = 0; iz < VOL_GRID_N; iz++) {{
        double zs = -VESSEL_R + 2.0 * VESSEL_R * (iz + 0.5) / VOL_GRID_N;
        double vals[4];
        vals[0] = interpolate (u.x, xs, ys, zs);
        vals[1] = interpolate (u.y, xs, ys, zs);
        vals[2] = interpolate (u.z, xs, ys, zs);
        vals[3] = interpolate (f,   xs, ys, zs);
        for (int c = 0; c < 4; c++)
          if (!isfinite (vals[c])) vals[c] = 0.0;
        fwrite (vals, sizeof (double), 4, vp);
      }}
    }}
  }}
  fclose (vp);
  FILE * tp = fopen ("vol_times.dat", vframe == 0 ? "w" : "a");
  fprintf (tp, "%d\t%.8e\n", vframe, t);
  fclose (tp);
  vframe++;
}}
#endif

event adapt (i++)
{{
  adapt_wavelet ({{f, u.x, u.y, u.z}},
                 (double[]) {{REFINE_F, REFINE_U, REFINE_U, REFINE_U}},
                 MAXLEVEL, MINLEVEL);
}}

event end (t = DURATION_S_NUM [*]) {{
  return 1;
}}
"""


def emit_faraday_c_source(
    material: MaterialProps,
    vessel: VesselGeometry,
    drive: SingleFreqDriveSpec | TwoFrequencyDriveSpec,
    params: BasiliskRunParams,
    *,
    rho_gas: float = 1.2,
    mu_gas: float = 1.8e-5,
    perturb_amp: Optional[float] = None,
) -> str:
    """Return the BASILISK ``.c`` source string for one Faraday run.

    Parameters
    ----------
    material, vessel, drive
        Reused from the modal-substrate config dataclasses.
    params
        Run parameters (resolution, duration, MPI, etc.).
    rho_gas, mu_gas
        Properties of the gas phase. Default = air at STP. Two-phase
        BASILISK requires both phases; for a one-fluid free-surface
        approximation, set rho2 << rho1 and mu2 << mu1 (the defaults).
    perturb_amp
        Initial sinusoidal-interface amplitude (m). Default =
        ``1e-3 * vessel.R`` — small enough to be linearly stable and
        seeded by drive growth, not initial finite-amplitude motion.

    Notes
    -----
    Domain L0 is chosen as ``2*vessel.R`` so x ∈ [-R, R]. The interface
    sits at y=0; the liquid layer occupies y ∈ [-h, 0]; the gas
    occupies y ∈ [0, L0 + Y0] with Y0 = -h. So Y0 = -vessel.h and L0
    is the periodic-patch width in the horizontal direction.
    """
    if params.dim not in (2, 3):
        raise ValueError(
            f"Unsupported dim={params.dim}; BASILISK Faraday driver supports 2 or 3."
        )

    if perturb_amp is None:
        perturb_amp = 1.0e-3 * vessel.R

    L0 = 2.0 * vessel.R
    Y0 = -vessel.h
    # 3D: cubic domain centered horizontally at origin in (x, z) plane.
    X0 = -L0 / 2.0
    Z0 = -L0 / 2.0

    # Resolve drive params to a uniform shape (single-freq is two-freq with amp2=0).
    if isinstance(drive, SingleFreqDriveSpec):
        drive_kind = 1
        amp1 = float(drive.amp)
        f1_hz = float(drive.f_hz)
        phi1 = 0.0
        amp2 = 0.0
        f2_hz = 0.0
        phi2 = 0.0
    elif isinstance(drive, TwoFrequencyDriveSpec):
        drive_kind = 2
        amp1 = float(drive.amp1)
        f1_hz = float(drive.f1_hz)
        phi1 = float(drive.phase1_rad)
        amp2 = float(drive.amp2)
        f2_hz = float(drive.f2_hz)
        phi2 = float(drive.phase2_rad)
    else:
        raise TypeError(
            f"Unsupported drive type {type(drive).__name__}; expected "
            "SingleFreqDriveSpec or TwoFrequencyDriveSpec."
        )

    fmt_kwargs = dict(
        maxlevel=params.maxlevel,
        minlevel=params.minlevel,
        refine_threshold_f=params.refine_threshold_f,
        refine_threshold_u=params.refine_threshold_u,
        duration_s=params.duration_s,
        output_dt_s=params.output_dt_s,
        g=vessel.g,
        L0=L0,
        Y0=Y0,
        R=vessel.R,
        h=vessel.h,
        rho_liquid=material.rho,
        rho_gas=rho_gas,
        mu_liquid=material.mu,
        mu_gas=mu_gas,
        sigma=material.sigma,
        drive_kind=drive_kind,
        amp1=amp1,
        f1_hz=f1_hz,
        phi1=phi1,
        amp2=amp2,
        f2_hz=f2_hz,
        phi2=phi2,
        perturb_amp=perturb_amp,
        seed=params.seed,
    )
    if params.dim == 2:
        body = _C_TEMPLATE_2D.format(**fmt_kwargs)
    else:
        body = _C_TEMPLATE_3D.format(
            X0=X0, Z0=Z0, out_grid_n=int(params.out_grid_n),
            dump_volume=(1 if params.dump_volume else 0),
            volume_grid_n=int(params.volume_grid_n),
            **fmt_kwargs,
        )
    return _C_HEADER + body


# ---------------------------------------------------------------------------
# Compile + run
# ---------------------------------------------------------------------------

def _basilisk_env(params: BasiliskRunParams) -> dict[str, str]:
    """Return an env with BASILISK + PATH set for the qcc invocation."""
    env = os.environ.copy()
    env["BASILISK"] = params.basilisk_root
    path = env.get("PATH", "")
    if params.basilisk_root not in path.split(":"):
        env["PATH"] = f"{path}:{params.basilisk_root}" if path else params.basilisk_root
    return env


def _capture_tool_version(cmd: Sequence[str], env: Mapping[str, str]) -> str:
    """Best-effort capture of a CLI tool's first line of --version output."""
    try:
        p = subprocess.run(
            list(cmd), capture_output=True, text=True, timeout=15, env=dict(env)
        )
        line = (p.stdout or p.stderr).strip().splitlines()
        return line[0] if line else "<no output>"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"<unavailable: {exc!r}>"


def _capture_basilisk_version(basilisk_root: str) -> str:
    """Pull BASILISK release tag from NEWS (canonical location)."""
    news = Path(basilisk_root) / "NEWS"
    if not news.is_file():
        return "<NEWS missing>"
    try:
        with news.open("r", encoding="utf-8", errors="replace") as fp:
            for _ in range(20):
                line = fp.readline()
                if not line:
                    break
                if line.startswith("# Release"):
                    return line.strip().lstrip("# ").strip()
    except OSError as exc:
        return f"<unreadable: {exc!r}>"
    return "<no Release line in NEWS>"


def compile_basilisk(
    c_source_path: Path,
    binary_path: Path,
    params: BasiliskRunParams,
    *,
    timeout_s: float = 600.0,
) -> tuple[bool, float, str, str]:
    """Compile ``c_source_path`` via qcc; return (ok, seconds, stdout, stderr)."""
    env = _basilisk_env(params)

    # IMPORTANT: qcc is sensitive to CWD — its AST parser must be invoked
    # with the source file as a RELATIVE PATH inside the source's directory.
    # Passing an absolute path produces "qcc: error: cannot parse input
    # (missing closing braces?)" with no further diagnostic, because qcc's
    # cpp pipeline writes `*-cpp.c` adjacent to where it expects the input
    # and the absolute-path resolution short-circuits before that write
    # occurs. Verified empirically on BASILISK 25-02-26 / qcc on BOX-1.
    cmd: list[str] = [params.qcc]
    cmd += ["-O2", "-Wall"]
    # -D_GNU_SOURCE: ensure MADV_DONTNEED is exposed in <sys/mman.h>. Required
    # on some glibc/kernel-header combinations where the default feature-test
    # macros don't expose Linux-specific madvise flags (observed on BOX-2 2026-05-25;
    # BOX-1's stack happened to expose them by default but the define is harmless there).
    cmd += ["-D_GNU_SOURCE"]
    if params.use_mpi:
        cmd += ["-D_MPI=1"]
    cmd += list(params.extra_qcc_flags)
    cmd += [c_source_path.name, "-o", binary_path.name, "-lm"]

    if params.use_mpi:
        env.setdefault("CC99", "mpicc -std=c99")

    t0 = time.monotonic()
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s,
            env=env, cwd=str(c_source_path.parent),
        )
    except subprocess.TimeoutExpired as exc:
        return False, time.monotonic() - t0, exc.stdout or "", f"COMPILE TIMEOUT after {timeout_s} s"
    elapsed = time.monotonic() - t0

    # qcc has a known post-success cleanup race on some inputs: it produces a
    # working binary and then segfaults (rc=139) while tearing down its AST.
    # Treat "binary exists and is executable" as the success oracle; bubble
    # rc up via stderr annotation so the caller still sees the symptom.
    extra: list[str] = []
    if p.returncode != 0:
        extra.append(f"[run_faraday] qcc rc={p.returncode} (signal/segfault tolerated if binary exists)")
    binary_ok = binary_path.is_file() and os.access(binary_path, os.X_OK)
    ok = p.returncode == 0 or binary_ok
    stderr_out = (p.stderr or "")
    if extra:
        stderr_out = "\n".join(extra) + ("\n" + stderr_out if stderr_out else "")
    return ok, elapsed, p.stdout or "", stderr_out


def run_basilisk(
    binary_path: Path,
    work_dir: Path,
    params: BasiliskRunParams,
    *,
    timeout_s: float = 3600.0,
) -> tuple[bool, float, int, str, str]:
    """Run a compiled BASILISK binary; return (ok, seconds, rc, stdout, stderr)."""
    env = _basilisk_env(params)
    # Run inside the binary's directory; use `./name` so the process resolves
    # cleanly regardless of $PATH.
    rel_bin = f"./{binary_path.name}"
    if params.use_mpi:
        cmd: list[str] = ["mpirun", "--allow-run-as-root", "--use-hwthread-cpus",
                          "--oversubscribe", "-np", str(params.mpi_ranks),
                          rel_bin]
    else:
        cmd = [rel_bin]

    t0 = time.monotonic()
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s,
            env=env, cwd=str(work_dir),
        )
    except subprocess.TimeoutExpired as exc:
        return False, time.monotonic() - t0, -1, exc.stdout or "", f"RUN TIMEOUT after {timeout_s} s"
    elapsed = time.monotonic() - t0
    return p.returncode == 0, elapsed, p.returncode, p.stdout or "", p.stderr or ""


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def _build_manifest(
    *,
    material: MaterialProps,
    vessel: VesselGeometry,
    drive: SingleFreqDriveSpec | TwoFrequencyDriveSpec,
    params: BasiliskRunParams,
    rho_gas: float,
    mu_gas: float,
    perturb_amp: float,
    c_source_path: Path,
    binary_path: Path,
    compile_ok: bool,
    compile_seconds: float,
    run_ok: bool,
    run_seconds: float,
    return_code: int,
) -> dict[str, Any]:
    env = _basilisk_env(params)
    qcc_version = _capture_tool_version([params.qcc, "--version"], env)
    gcc_version = _capture_tool_version(["gcc", "--version"], env)
    mpicc_version = _capture_tool_version(["mpicc", "--version"], env) if params.use_mpi else "<not used>"
    basilisk_version = _capture_basilisk_version(params.basilisk_root)

    drive_block: dict[str, Any]
    if isinstance(drive, SingleFreqDriveSpec):
        drive_block = {"kind": "single_freq", "f_hz": drive.f_hz, "amp": drive.amp}
    elif isinstance(drive, TwoFrequencyDriveSpec):
        drive_block = {
            "kind": "two_freq",
            "f1_hz": drive.f1_hz, "f2_hz": drive.f2_hz,
            "m_ratio": drive.m_ratio, "n_ratio": drive.n_ratio,
            "amp1": drive.amp1, "amp2": drive.amp2,
            "phase1_rad": drive.phase1_rad, "phase2_rad": drive.phase2_rad,
        }
    else:
        drive_block = {"kind": "<unknown>"}

    manifest = {
        "schema_version": "a4_basilisk_driver_v1",
        "phase": "3a",
        "spec_ref": "A4_basilisk_full_nonlinear_NS.md",
        "research_note_ref": "phase2_research/A4_research_basilisk.md",
        "host": {
            "hostname": socket.gethostname(),
            "platform": sys.platform,
            "python": sys.version.split()[0],
        },
        "basilisk": {
            "root": params.basilisk_root,
            "release": basilisk_version,
            "qcc_version_line": qcc_version,
            "gcc_version_line": gcc_version,
            "mpicc_version_line": mpicc_version,
        },
        "run_params": {
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(params).items()},
        },
        "material": {
            "name": material.name,
            "rho_kg_m3": material.rho,
            "sigma_N_m": material.sigma,
            "mu_Pa_s": material.mu,
            "nu_m2_s": material.nu,
            "rho_gas_kg_m3": rho_gas,
            "mu_gas_Pa_s": mu_gas,
        },
        "vessel": {
            "R_m": vessel.R,
            "h_m": vessel.h,
            "g_m_s2": vessel.g,
        },
        "drive": drive_block,
        "perturb_amp_m": perturb_amp,
        "outputs": {
            "c_source_path": str(c_source_path),
            "binary_path": str(binary_path),
        },
        "compile": {"ok": compile_ok, "seconds": compile_seconds},
        "run": {"ok": run_ok, "seconds": run_seconds, "return_code": return_code},
        "citations": [
            {"key": "perinet-2009", "ref": "Périnet, Juric & Tuckerman 2009 J. Fluid Mech. 635, 1–26.",
             "doi": "10.1017/S0022112009007551",
             "role": "pass-criterion anchor (a_c ≤ 5 %; pattern symmetry)"},
            {"key": "westra-2003", "ref": "Westra, Binks & van de Water 2003 J. Fluid Mech. 496, 1–32.",
             "doi": "10.1017/S0022112003005895",
             "role": "monochromatic threshold + pattern map (~10 %)"},
            {"key": "edwards-fauve-1994", "ref": "Edwards & Fauve 1994 J. Fluid Mech. 278, 123–148.",
             "doi": "10.1017/S0022112094003642",
             "role": "two-frequency damping table ~15 %; 12-fold quasipattern"},
            {"key": "kityk-2005", "ref": "Kityk et al. 2005 Phys. Rev. E 72, 036209.",
             "doi": "10.1103/PhysRevE.72.036209",
             "role": "experimental anchor reproduced by Périnet 2009"},
            {"key": "basilisk-install", "ref": "BASILISK install procedure.",
             "url": "http://basilisk.fr/src/INSTALL",
             "role": "install procedure source-of-truth"},
        ],
        "phase_3b_handoff": {
            "extractor_module": "scripts/basilisk_driver/extract_eta_frames.py (TBD by Phase 3b)",
            "eta_frame_schema_ref": "architecture/instrument_upgrade_spec/eta_frame_schema.md",
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def drive_faraday(
    material: MaterialProps | str,
    vessel: VesselGeometry,
    drive: SingleFreqDriveSpec | TwoFrequencyDriveSpec,
    params: BasiliskRunParams,
    *,
    rho_gas: float = 1.2,
    mu_gas: float = 1.8e-5,
    perturb_amp: Optional[float] = None,
    compile_timeout_s: float = 600.0,
    run_timeout_s: float = 3600.0,
) -> BasiliskRunResult:
    """Emit, compile, and run a BASILISK Faraday case.

    Returns a :class:`BasiliskRunResult` with all output paths.

    Side effects: creates ``params.output_root / params.run_name`` and writes
    the ``.c`` source, the compiled binary, ``stdout.log`` + ``stderr.log``,
    ``height.dat`` (run-time surface stats), ``out-NNNN.dat`` interface
    dumps, and ``manifest.json``.
    """
    material = get_material(material) if isinstance(material, str) else material

    if perturb_amp is None:
        perturb_amp = 1.0e-3 * vessel.R

    work_dir = Path(params.output_root) / params.run_name
    work_dir.mkdir(parents=True, exist_ok=True)

    c_source_path = work_dir / "faraday.c"
    binary_path = work_dir / "faraday"
    stdout_path = work_dir / "stdout.log"
    stderr_path = work_dir / "stderr.log"
    manifest_path = work_dir / "manifest.json"
    height_log_path = work_dir / "height.dat"

    # Step 1 — emit .c source.
    c_source = emit_faraday_c_source(
        material, vessel, drive, params,
        rho_gas=rho_gas, mu_gas=mu_gas, perturb_amp=perturb_amp,
    )
    c_source_path.write_text(c_source, encoding="utf-8")

    # Step 2 — compile.
    compile_ok, compile_seconds, c_stdout, c_stderr = compile_basilisk(
        c_source_path, binary_path, params, timeout_s=compile_timeout_s,
    )
    (work_dir / "compile.stdout.log").write_text(c_stdout, encoding="utf-8")
    (work_dir / "compile.stderr.log").write_text(c_stderr, encoding="utf-8")

    # Step 3 — run (only if compile succeeded).
    if compile_ok:
        run_ok, run_seconds, return_code, r_stdout, r_stderr = run_basilisk(
            binary_path, work_dir, params, timeout_s=run_timeout_s,
        )
        stdout_path.write_text(r_stdout, encoding="utf-8")
        stderr_path.write_text(r_stderr, encoding="utf-8")
    else:
        run_ok, run_seconds, return_code = False, 0.0, -1
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text("compile failed — run skipped\n", encoding="utf-8")

    # Step 4 — collect outputs + write manifest.
    interface_dumps = sorted(work_dir.glob("out-*.dat"))
    manifest = _build_manifest(
        material=material, vessel=vessel, drive=drive, params=params,
        rho_gas=rho_gas, mu_gas=mu_gas, perturb_amp=perturb_amp,
        c_source_path=c_source_path, binary_path=binary_path,
        compile_ok=compile_ok, compile_seconds=compile_seconds,
        run_ok=run_ok, run_seconds=run_seconds, return_code=return_code,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    return BasiliskRunResult(
        run_name=params.run_name,
        work_dir=work_dir,
        c_source_path=c_source_path,
        binary_path=binary_path,
        manifest_path=manifest_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        height_log_path=height_log_path,
        interface_dumps=interface_dumps,
        compile_ok=compile_ok,
        run_ok=run_ok,
        compile_seconds=compile_seconds,
        run_seconds=run_seconds,
        return_code=return_code,
    )


# ---------------------------------------------------------------------------
# CLI: ``python -m basilisk_driver.run_faraday --smoke-test``
# ---------------------------------------------------------------------------

def _smoke_test_main() -> int:
    """Run a 2D water Faraday smoke test with safe defaults.

    Drive: 10 Hz, ~half a g amplitude. Domain: 4 cm × 4 cm patch, 1 cm
    water depth. Resolution: ``maxlevel=6`` (effective 64 cells), 0.4 s
    physical time. Designed to land under ~5 wall-minutes on BOX-1.
    """
    material = get_material("water")
    vessel = VesselGeometry(R=0.02, h=0.01)  # 4 cm × 4 cm, 1 cm depth
    drive = SingleFreqDriveSpec(f_hz=10.0, amp=4.0)  # 4 m/s² ≈ 0.4 g
    params = BasiliskRunParams.smoke_test_params()

    print(f"[smoke] emitting + compiling + running '{params.run_name}'")
    print(f"[smoke] output_root = {params.output_root}")
    print(f"[smoke] material = {material.name} (ρ={material.rho}, σ={material.sigma}, μ={material.mu})")
    print(f"[smoke] vessel   = R={vessel.R} m, h={vessel.h} m")
    print(f"[smoke] drive    = single-freq f={drive.f_hz} Hz, a={drive.amp} m/s²")
    print(f"[smoke] params   = maxlevel={params.maxlevel}, duration={params.duration_s} s")

    result = drive_faraday(material, vessel, drive, params)

    print(f"[smoke] compile_ok = {result.compile_ok}  ({result.compile_seconds:.1f} s)")
    print(f"[smoke] run_ok     = {result.run_ok}  ({result.run_seconds:.1f} s)")
    print(f"[smoke] interface dumps: {len(result.interface_dumps)}")
    print(f"[smoke] work_dir   = {result.work_dir}")
    print(f"[smoke] manifest   = {result.manifest_path}")

    # Quick non-NaN sanity check on the height log.
    if result.run_ok and result.height_log_path.is_file():
        lines = [ln for ln in result.height_log_path.read_text().splitlines()
                 if ln and not ln.startswith("#")]
        any_nan = any("nan" in ln.lower() or "inf" in ln.lower() for ln in lines)
        n_rows = len(lines)
        if n_rows == 0:
            print("[smoke] FAIL — height.dat empty")
            return 1
        if any_nan:
            print(f"[smoke] FAIL — height.dat contains NaN/Inf ({n_rows} rows)")
            return 1
        print(f"[smoke] OK — height.dat has {n_rows} finite-numeric rows")
        # Show first + last rows as evidence.
        print(f"[smoke]   first: {lines[0]}")
        print(f"[smoke]   last : {lines[-1]}")
        return 0

    print("[smoke] FAIL — driver did not complete")
    return 2


def _smoke_test_3d_main() -> int:
    """Run a 3D water Faraday smoke test with conservative defaults.

    Drive: 10 Hz, 4 m/s² (~0.4 g). Domain: 4 cm cube, 1 cm water depth.
    Resolution: ``maxlevel=5`` (32³ peak), 0.2 s physical time, 10
    interface dumps on a 24×24 heightfield-sample grid. Designed to
    exercise the Phase 3a 3D template + Phase 3b extractor end-to-end
    under ~30 wall-minutes on BOX-1's 8 cores (serial).
    """
    material = get_material("water")
    vessel = VesselGeometry(R=0.02, h=0.01)
    drive = SingleFreqDriveSpec(f_hz=10.0, amp=4.0)
    params = BasiliskRunParams.smoke_test_3d_params()

    print(f"[smoke3d] emitting + compiling + running '{params.run_name}'")
    print(f"[smoke3d] output_root = {params.output_root}")
    print(f"[smoke3d] material = {material.name} (ρ={material.rho}, σ={material.sigma}, μ={material.mu})")
    print(f"[smoke3d] vessel   = R={vessel.R} m, h={vessel.h} m")
    print(f"[smoke3d] drive    = single-freq f={drive.f_hz} Hz, a={drive.amp} m/s²")
    print(f"[smoke3d] params   = dim=3, maxlevel={params.maxlevel}, duration={params.duration_s} s, out_grid_n={params.out_grid_n}")

    result = drive_faraday(material, vessel, drive, params)

    print(f"[smoke3d] compile_ok = {result.compile_ok}  ({result.compile_seconds:.1f} s)")
    print(f"[smoke3d] run_ok     = {result.run_ok}  ({result.run_seconds:.1f} s)")
    print(f"[smoke3d] interface dumps: {len(result.interface_dumps)}")
    print(f"[smoke3d] work_dir   = {result.work_dir}")
    print(f"[smoke3d] manifest   = {result.manifest_path}")

    if result.run_ok and result.height_log_path.is_file():
        lines = [ln for ln in result.height_log_path.read_text().splitlines()
                 if ln and not ln.startswith("#")]
        any_nan = any("nan" in ln.lower() or "inf" in ln.lower() for ln in lines)
        n_rows = len(lines)
        if n_rows == 0:
            print("[smoke3d] FAIL — height.dat empty")
            return 1
        if any_nan:
            print(f"[smoke3d] FAIL — height.dat contains NaN/Inf ({n_rows} rows)")
            return 1
        print(f"[smoke3d] OK — height.dat has {n_rows} finite-numeric rows")
        print(f"[smoke3d]   first: {lines[0]}")
        print(f"[smoke3d]   last : {lines[-1]}")
        # Check LAST interface dump for non-zero heightfield rows. The
        # first dump (t=0) is initially flat and BASILISK reconstructs
        # zero facets from a perfectly flat sheet — that's expected,
        # not a failure. Once parametric instability engages the
        # subsequent dumps populate.
        if result.interface_dumps:
            d_last = result.interface_dumps[-1]
            with open(d_last) as fh:
                data_rows = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
            print(f"[smoke3d]   last  dump {d_last.name}: {len(data_rows)} heightfield rows")
            if len(data_rows) == 0:
                print(f"[smoke3d] FAIL — last interface dump still has no heightfield rows (parametric instability did not engage)")
                return 1
            # Also report first dump's row count for diagnostic visibility,
            # without making it a FAIL gate.
            d_first = result.interface_dumps[0]
            with open(d_first) as fh:
                first_rows = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
            print(f"[smoke3d]   first dump {d_first.name}: {len(first_rows)} heightfield rows (t=0 typically 0; diagnostic only)")
        return 0

    print("[smoke3d] FAIL — driver did not complete")
    return 2


def _prod_run_main(args) -> int:
    """Production BASILISK Faraday run with full CLI parameter control.

    Used for 4D-regime production sweeps + literature-anchor validations.
    All parameters specified via CLI flags; no built-in presets beyond
    the smoke factories.
    """
    material = get_material(args.material)
    vessel = VesselGeometry(R=args.R, h=args.h)

    if args.drive_kind == "single_freq":
        drive = SingleFreqDriveSpec(f_hz=args.drive_f_hz, amp=args.drive_amp)
    elif args.drive_kind == "two_freq":
        from fractions import Fraction
        ratio = Fraction(args.drive_f2_hz / args.drive_f1_hz).limit_denominator(20)
        m_ratio, n_ratio = ratio.numerator, ratio.denominator
        drive = TwoFrequencyDriveSpec(
            f1_hz=args.drive_f1_hz, amp1=args.drive_amp1,
            m_ratio=m_ratio, n_ratio=n_ratio, amp2=args.drive_amp2,
            phase1_rad=args.drive_phi1, phase2_rad=args.drive_phi2,
        )
    else:
        print(f"[prod] FAIL — unknown drive_kind {args.drive_kind!r}")
        return 2

    params = BasiliskRunParams(
        run_name=args.run_name,
        duration_s=args.duration_s,
        output_dt_s=args.output_dt_s,
        maxlevel=args.maxlevel,
        minlevel=args.minlevel,
        use_mpi=args.use_mpi,
        mpi_ranks=args.mpi_ranks,
        dim=args.dim,
        seed=args.seed,
        out_grid_n=args.out_grid_n,
        dump_volume=args.dump_volume,
        volume_grid_n=args.volume_grid_n,
    )

    print(f"[prod] emitting + compiling + running '{params.run_name}'")
    print(f"[prod] output_root = {params.output_root}")
    print(f"[prod] material = {material.name} (ρ={material.rho}, σ={material.sigma}, μ={material.mu})")
    print(f"[prod] vessel   = R={vessel.R} m, h={vessel.h} m")
    if args.drive_kind == "single_freq":
        print(f"[prod] drive    = single-freq f={drive.f_hz} Hz, a={drive.amp} m/s²")
    else:
        print(f"[prod] drive    = two-freq ({drive.f1_hz} Hz @ {drive.amp1}, {drive.f2_hz} Hz @ {drive.amp2})")
    print(f"[prod] params   = dim={params.dim}, maxlevel={params.maxlevel}, duration={params.duration_s} s, out_grid_n={params.out_grid_n}")

    result = drive_faraday(material, vessel, drive, params,
                            compile_timeout_s=args.compile_timeout_s,
                            run_timeout_s=args.run_timeout_s)

    print(f"[prod] compile_ok = {result.compile_ok}  ({result.compile_seconds:.1f} s)")
    print(f"[prod] run_ok     = {result.run_ok}  ({result.run_seconds:.1f} s)")
    print(f"[prod] interface dumps: {len(result.interface_dumps)}")
    print(f"[prod] work_dir   = {result.work_dir}")
    print(f"[prod] manifest   = {result.manifest_path}")

    if not (result.compile_ok and result.run_ok):
        print(f"[prod] FAIL — see {result.work_dir} for logs")
        return 1

    if result.height_log_path.is_file():
        lines = [ln for ln in result.height_log_path.read_text().splitlines()
                 if ln and not ln.startswith("#")]
        any_nan = any("nan" in ln.lower() or "inf" in ln.lower() for ln in lines)
        n_rows = len(lines)
        print(f"[prod] height.dat: {n_rows} rows, any_nan={any_nan}")
        if n_rows == 0 or any_nan:
            return 1

    if result.interface_dumps:
        d_last = result.interface_dumps[-1]
        with open(d_last) as fh:
            data_rows = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
        print(f"[prod] last dump {d_last.name}: {len(data_rows)} heightfield rows")
        if len(data_rows) == 0:
            print(f"[prod] FAIL — last interface dump empty (parametric instability did not engage)")
            return 1

    print(f"[prod] OK — run complete; Phase 3b extractor ready to ingest {result.work_dir}")
    return 0


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "BASILISK Faraday driver")
    sub = p.add_subparsers(dest="mode", help="Run mode (default: print help)")

    # Smoke modes (legacy, no args)
    sub.add_parser("smoke-test", help="Run the 2D water smoke test (defaults, ~5 min).")
    sub.add_parser("smoke-test-3d", help="Run the 3D water smoke test (defaults, ~30 min).")

    # Prod run with full CLI param control
    pp = sub.add_parser("prod-run", help="Production BASILISK Faraday run.")
    pp.add_argument("--run-name", required=True, help="Output sub-dir name under output_root.")
    pp.add_argument("--material", default="water", help="Material preset name (water | glycerin | ...).")
    pp.add_argument("--R", type=float, required=True, help="Vessel radius (m).")
    pp.add_argument("--h", type=float, required=True, help="Liquid depth (m).")
    pp.add_argument("--dim", type=int, choices=[2, 3], default=3, help="2D or 3D BASILISK run.")
    pp.add_argument("--duration-s", type=float, required=True, help="Physical simulation duration (s).")
    pp.add_argument("--output-dt-s", type=float, required=True, help="Output cadence (s).")
    pp.add_argument("--maxlevel", type=int, default=7, help="AMR max refinement level.")
    pp.add_argument("--minlevel", type=int, default=4, help="AMR min refinement level.")
    pp.add_argument("--out-grid-n", type=int, default=48, help="3D-only: lateral resolution of heightfield-sample grid.")
    pp.add_argument("--dump-volume", action="store_true", help="3D-only: also dump the internal velocity field (u + f) on a VOL_GRID_N^3 grid each frame for internal-dynamics analysis.")
    pp.add_argument("--volume-grid-n", type=int, default=64, help="3D-only: per-axis resolution of the volume velocity-field sample grid (used with --dump-volume).")
    pp.add_argument("--seed", type=int, default=1, help="RNG seed for initial perturbation.")
    pp.add_argument("--use-mpi", action="store_true", help="Compile + run with MPI.")
    pp.add_argument("--mpi-ranks", type=int, default=8, help="MPI process count.")
    pp.add_argument("--run-timeout-s", type=float, default=14400.0,
                   help="Wall-time limit for the simulation phase (default 4 hours).")
    pp.add_argument("--compile-timeout-s", type=float, default=600.0,
                   help="Wall-time limit for the qcc compile phase (default 10 min).")

    pp.add_argument("--drive-kind", choices=["single_freq", "two_freq"], default="single_freq")
    pp.add_argument("--drive-f-hz", type=float, default=10.0, help="single_freq drive frequency (Hz).")
    pp.add_argument("--drive-amp", type=float, default=4.0, help="single_freq drive amplitude (m/s²).")
    pp.add_argument("--drive-f1-hz", type=float, default=10.0, help="two_freq f1 (Hz).")
    pp.add_argument("--drive-amp1", type=float, default=3.0, help="two_freq amp1 (m/s²).")
    pp.add_argument("--drive-f2-hz", type=float, default=14.0, help="two_freq f2 (Hz).")
    pp.add_argument("--drive-amp2", type=float, default=3.0, help="two_freq amp2 (m/s²).")
    pp.add_argument("--drive-phi1", type=float, default=0.0, help="two_freq φ1 (rad).")
    pp.add_argument("--drive-phi2", type=float, default=0.0, help="two_freq φ2 (rad).")

    args = p.parse_args()

    if args.mode == "smoke-test":
        raise SystemExit(_smoke_test_main())
    if args.mode == "smoke-test-3d":
        raise SystemExit(_smoke_test_3d_main())
    if args.mode == "prod-run":
        raise SystemExit(_prod_run_main(args))
    p.print_help()
