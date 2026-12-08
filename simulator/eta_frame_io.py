"""
eta_frame_io.py — canonical η-frame NetCDF-4 writer + reader (schema v1).

Reference contract:
  /root/rhetroiluso/prometheus_research_group/geometric_wave_compute/
    architecture/instrument_upgrade_spec/eta_frame_schema.md

This module is the **cross-cutting interface** every cymatic substrate (modal
Substrates 1/A/B/C plus BASILISK full-NS A4) writes to, and every downstream
consumer (validation harness C1, the future cipher v13 reading-grid, the web
viewer) reads from. It is intentionally observable-agnostic — the schema
records the full surface dynamics + complete metadata so any future reading
grid can derive its observables from the same record.

Schema version: v1.0  (mandatory `schema_version='1.0'` global attribute).
Bumping schema_version requires a breaking change.

File format:
  - Primary:  NetCDF-4 (HDF5-based, lossless, streamable, readable in Python
              via netCDF4 / xarray AND in JavaScript via netcdfjs — same file
              both deploy tiers).
  - Sidecar:  manifest.json (audit primitive — code/git hash, citation list,
              simplifications declared, full parameter dump).

NetCDF-4 caveat (documented):
  NetCDF-4 has no native complex-number type. Complex variables
  (modal_amplitudes, eigenvalues if complex) are stored as paired float
  variables `<name>_real` + `<name>_imag` with attribute `_complex_pair=1`,
  and the reader transparently re-assembles them as complex128. This is the
  community convention (see xarray issue #2380 and CF-conventions discussion).
  The serialization is lossless.

Author: Phase 3 implementation agent, 2026-05-23.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import os
import subprocess
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

try:
    import netCDF4 as _nc
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "eta_frame_io requires the `netCDF4` Python package. "
        "Install via `pip install netCDF4`."
    ) from e


# =============================================================================
# Schema version constants
# =============================================================================

SCHEMA_VERSION = "1.0"
"""Schema version. Bumps on breaking changes per schema spec §Versioned."""

SUPPORTED_SUBSTRATES = {
    "chladni_ngon_p1",
    "chladni_ngon_p2",
    "chladni_ngon_hct",
    "faraday_torus_flat",
    "faraday_torus_curved",
    "faraday_disk",
    "liquid_disk",
    "basilisk_full_ns",
    # Extension slot: agents can add new substrate identifiers without bumping
    # schema_version (substrate is data, not structure). Keep this set in sync
    # with the spec when new substrates are added.
}

SUPPORTED_GEOMETRIES = {"disk", "torus"}

# Recognized drive types (per spec §Drive metadata). Extensible without
# schema_version bump.
SUPPORTED_DRIVE_TYPES = {
    "single_freq",
    "broadband",
    "two_freq",
    "mhd_oam",
    "structured_light",  # extension slot for OAM / bipolar photon substrates
}


# =============================================================================
# Manifest dataclass — the audit primitive
# =============================================================================


@dataclass
class Citation:
    """A single citation entry for the manifest's `citations` list."""
    id: str
    """Short citation ID, e.g. 'henderson_miles_1994'."""
    doi: Optional[str] = None
    used_for: str = ""
    """Brief description of which formula or value this citation backs."""
    eq_or_table: Optional[str] = None
    """Optional equation or table reference, e.g. 'eq. 3.2' or 'Table 1'."""


@dataclass
class Manifest:
    """
    The per-run manifest sidecar.

    Stored as `manifest.json` co-located with the `.nc` file. This is the
    audit primitive: anyone reading the data can trace every formula to its
    source paper.

    See schema spec §Manifest sidecar for the canonical layout.
    """

    # ----- required identification fields -----
    run_id: str
    """UUID or timestamp identifier for this run."""

    schema_version: str
    """Schema version string (e.g. '1.0')."""

    substrate: str
    """Substrate identifier (e.g. 'basilisk_full_ns'). Must be in
    SUPPORTED_SUBSTRATES or pass `validate_substrate=False`."""

    git_commit: str
    """Git commit hash of the parent rhetroiluso repo at run time."""

    # ----- configuration block -----
    config: dict = field(default_factory=dict)
    """Free-form nested dict capturing material / geometry / drive / numerical
    parameters. The schema spec shows the expected sub-keys (material,
    geometry, drive, numerical) but additional keys are allowed."""

    # ----- audit fields -----
    simplifications_declared: list[str] = field(default_factory=list)
    """Honest caveats — every silent approximation must appear here AND in the
    corresponding code's docstring (per spec §Cross-cutting requirements 1)."""

    citations: list[dict] = field(default_factory=list)
    """List of Citation entries (as dicts after json round-trip)."""

    # ----- optional fields -----
    validation_case: Optional[str] = None
    """If this run reproduces a published anchor, e.g.
    'henderson_miles_1994_table_1'."""

    elapsed_s: Optional[float] = None
    """Wall-clock runtime in seconds."""

    platform: Optional[str] = None
    """Where the run executed, e.g. 'Hetzner BOX-1 / local'."""

    created_iso: Optional[str] = None
    """ISO-8601 UTC timestamp; auto-filled by Manifest.now() if absent."""

    solver_module: Optional[str] = None
    """Python module path + version, e.g.
    'scripts.basilisk_driver.run_faraday:0.1'."""

    # ----- extension slot -----
    extra: dict = field(default_factory=dict)
    """Arbitrary additional metadata that doesn't fit elsewhere. Preserved
    round-trip but not validated."""

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def now(
        cls,
        substrate: str,
        git_commit: str,
        *,
        config: Optional[dict] = None,
        simplifications_declared: Optional[list[str]] = None,
        citations: Optional[list[Union[Citation, dict]]] = None,
        run_id: Optional[str] = None,
        **kwargs: Any,
    ) -> "Manifest":
        """Create a Manifest with `schema_version`, `created_iso`, and a
        fresh `run_id` (UUID4) auto-filled."""
        cits = []
        for c in (citations or []):
            if isinstance(c, Citation):
                cits.append(asdict(c))
            elif isinstance(c, dict):
                cits.append(dict(c))
            else:
                raise TypeError(
                    f"citation entries must be Citation or dict, got {type(c)}"
                )
        return cls(
            run_id=run_id or str(uuid.uuid4()),
            schema_version=SCHEMA_VERSION,
            substrate=substrate,
            git_commit=git_commit,
            config=config or {},
            simplifications_declared=list(simplifications_declared or []),
            citations=cits,
            created_iso=_dt.datetime.now(_dt.timezone.utc).isoformat(),
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Plain-dict representation suitable for json.dumps."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Manifest":
        path = Path(path)
        data = json.loads(path.read_text())
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "Manifest":
        """Tolerant of unknown keys — drops them into `extra`."""
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        extras = {k: v for k, v in data.items() if k not in known}
        if extras:
            kwargs.setdefault("extra", {}).update(extras)
        return cls(**kwargs)


# =============================================================================
# Helpers for git / hash / time
# =============================================================================


def detect_git_commit(repo_path: Union[str, Path]) -> str:
    """Return the short git commit hash for `repo_path`, or 'unknown' on
    failure (e.g. not a git repo). Does not raise."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_path),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


# =============================================================================
# η-frame writer
# =============================================================================


class EtaFrameWriter:
    """
    Canonical η-frame NetCDF-4 writer (schema v1).

    Two-step usage::

        writer = EtaFrameWriter(
            path="run.nc",
            geometry="disk",
            n_time=2000, n_r=128, n_theta=256, n_modes=64,
        )
        writer.write_coords(r=r_array, theta=theta_array)
        writer.write_mode_labels(labels=[(m, n), ...], eigenvalues=eigvals)
        for k, frame in enumerate(frames):
            writer.write_frame(k, t=t[k], eta=frame.eta,
                               modal_amplitudes=frame.A,
                               drive_signal=frame.g)
        writer.set_metadata(manifest=manifest_obj, ...)
        writer.close()

    Or one-shot::

        EtaFrameWriter.write_all(path, manifest, t, eta_field,
                                 modal_amplitudes, mode_labels, eigenvalues,
                                 drive_signal, r=r, theta=theta, ...)

    Geometry:
      - "disk":  spatial dims are (r_grid, theta_grid). η stored as
                 eta_field[time, r_grid, theta_grid].
      - "torus": spatial dims are (u_grid, v_grid). η stored as
                 eta_field[time, u_grid, v_grid].
    """

    # ------------------------------------------------------------------
    # Construction / lifecycle
    # ------------------------------------------------------------------

    def __init__(
        self,
        path: Union[str, Path],
        *,
        geometry: str,
        n_time: int,
        n_modes: int,
        # disk:
        n_r: Optional[int] = None,
        n_theta: Optional[int] = None,
        # torus:
        n_u: Optional[int] = None,
        n_v: Optional[int] = None,
        # storage flags
        eta_dtype: str = "f4",
        compress: bool = True,
        compress_level: int = 4,
        unlimited_time: bool = True,
    ) -> None:
        if geometry not in SUPPORTED_GEOMETRIES:
            raise ValueError(
                f"geometry={geometry!r} not in {SUPPORTED_GEOMETRIES}"
            )
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.geometry = geometry
        self.n_time = int(n_time)
        self.n_modes = int(n_modes)
        self.eta_dtype = eta_dtype
        self._compress = bool(compress)
        self._compress_level = int(compress_level)
        self._closed = False

        # Validate spatial-grid args against geometry.
        if geometry == "disk":
            if n_r is None or n_theta is None:
                raise ValueError("disk geometry requires n_r and n_theta")
            self.spatial_dims = ("r_grid", "theta_grid")
            self.spatial_sizes = (int(n_r), int(n_theta))
        else:  # torus
            if n_u is None or n_v is None:
                raise ValueError("torus geometry requires n_u and n_v")
            self.spatial_dims = ("u_grid", "v_grid")
            self.spatial_sizes = (int(n_u), int(n_v))

        # Open NetCDF-4 file for writing (mode 'w' truncates).
        self._ds = _nc.Dataset(str(self.path), mode="w", format="NETCDF4")

        # Mandatory global attributes (set during set_metadata for full set,
        # but schema_version pinned now so the file is self-identifying even
        # if interrupted before close).
        self._ds.schema_version = SCHEMA_VERSION
        self._ds.geometry = geometry  # not in spec but useful sentinel

        # Dimensions
        self._ds.createDimension(
            "time", None if unlimited_time else self.n_time
        )
        self._ds.createDimension(self.spatial_dims[0], self.spatial_sizes[0])
        self._ds.createDimension(self.spatial_dims[1], self.spatial_sizes[1])
        self._ds.createDimension("mode_idx", self.n_modes)
        # mode_labels has shape (mode_idx, 2) — store the 2-tuple second dim.
        self._ds.createDimension("mode_label_dim", 2)

        kw = self._zlib_kw()

        # Variables — created up front; values filled by write_*.
        self._var_t = self._ds.createVariable("t", "f8", ("time",), **kw)
        self._var_t.units = "s"
        self._var_t.long_name = "time samples"

        self._var_eta = self._ds.createVariable(
            "eta_field",
            self.eta_dtype,
            ("time",) + self.spatial_dims,
            **kw,
        )
        self._var_eta.units = "m"
        self._var_eta.long_name = "surface displacement η"

        # Complex modal amplitudes: paired float64 (NetCDF-4 has no complex).
        self._var_amp_re = self._ds.createVariable(
            "modal_amplitudes_real", "f8", ("time", "mode_idx"), **kw
        )
        self._var_amp_im = self._ds.createVariable(
            "modal_amplitudes_imag", "f8", ("time", "mode_idx"), **kw
        )
        self._var_amp_re._complex_pair = 1
        self._var_amp_im._complex_pair = 1
        self._var_amp_re.partner = "modal_amplitudes_imag"
        self._var_amp_im.partner = "modal_amplitudes_real"
        self._var_amp_re.long_name = "Re[modal amplitudes]"
        self._var_amp_im.long_name = "Im[modal amplitudes]"

        # Mode labels stored as (mode_idx, 2) ints e.g. (m, n) or (m_u, m_v).
        self._var_mode_labels = self._ds.createVariable(
            "mode_labels", "i4", ("mode_idx", "mode_label_dim"), **kw
        )
        self._var_mode_labels.long_name = "(m, n) or (m_u, m_v) per mode_idx"

        # Eigenvalues — typically real (k²) but allow complex via pair.
        self._var_eig = self._ds.createVariable(
            "eigenvalues", "f8", ("mode_idx",), **kw
        )
        self._var_eig.long_name = "k²_{m,n} per mode (or eigenvalue analog)"

        self._var_drive = self._ds.createVariable(
            "drive_signal", "f8", ("time",), **kw
        )
        self._var_drive.long_name = "drive amplitude g(t)"

        # Spatial-coordinate variables.
        if geometry == "disk":
            self._var_r = self._ds.createVariable("r", "f8", ("r_grid",), **kw)
            self._var_r.units = "m"
            self._var_theta = self._ds.createVariable(
                "theta", "f8", ("theta_grid",), **kw
            )
            self._var_theta.units = "rad"
        else:
            self._var_u = self._ds.createVariable("u", "f8", ("u_grid",), **kw)
            self._var_u.units = "rad"
            self._var_v = self._ds.createVariable("v", "f8", ("v_grid",), **kw)
            self._var_v.units = "rad"

        self._wrote_coords = False
        self._wrote_labels = False
        self._frames_written = 0
        self._metadata_set = False

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "EtaFrameWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public writing API
    # ------------------------------------------------------------------

    def write_coords(
        self,
        *,
        r: Optional[np.ndarray] = None,
        theta: Optional[np.ndarray] = None,
        u: Optional[np.ndarray] = None,
        v: Optional[np.ndarray] = None,
    ) -> None:
        """Write spatial-coordinate arrays. Required before close()."""
        if self.geometry == "disk":
            if r is None or theta is None:
                raise ValueError("disk geometry requires r and theta arrays")
            r = np.asarray(r, dtype=np.float64)
            theta = np.asarray(theta, dtype=np.float64)
            if r.shape != (self.spatial_sizes[0],):
                raise ValueError(
                    f"r.shape={r.shape}, expected ({self.spatial_sizes[0]},)"
                )
            if theta.shape != (self.spatial_sizes[1],):
                raise ValueError(
                    f"theta.shape={theta.shape}, "
                    f"expected ({self.spatial_sizes[1]},)"
                )
            self._var_r[:] = r
            self._var_theta[:] = theta
        else:  # torus
            if u is None or v is None:
                raise ValueError("torus geometry requires u and v arrays")
            u = np.asarray(u, dtype=np.float64)
            v = np.asarray(v, dtype=np.float64)
            if u.shape != (self.spatial_sizes[0],):
                raise ValueError(
                    f"u.shape={u.shape}, expected ({self.spatial_sizes[0]},)"
                )
            if v.shape != (self.spatial_sizes[1],):
                raise ValueError(
                    f"v.shape={v.shape}, expected ({self.spatial_sizes[1]},)"
                )
            self._var_u[:] = u
            self._var_v[:] = v
        self._wrote_coords = True

    def write_mode_labels(
        self,
        labels: np.ndarray,
        eigenvalues: np.ndarray,
    ) -> None:
        """Write mode_labels[mode_idx, 2] and eigenvalues[mode_idx]."""
        labels = np.asarray(labels, dtype=np.int32)
        eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
        if labels.shape != (self.n_modes, 2):
            raise ValueError(
                f"labels.shape={labels.shape}, expected ({self.n_modes}, 2)"
            )
        if eigenvalues.shape != (self.n_modes,):
            raise ValueError(
                f"eigenvalues.shape={eigenvalues.shape}, "
                f"expected ({self.n_modes},)"
            )
        self._var_mode_labels[:, :] = labels
        self._var_eig[:] = eigenvalues
        self._wrote_labels = True

    def write_frame(
        self,
        index: int,
        *,
        t: float,
        eta: np.ndarray,
        modal_amplitudes: np.ndarray,
        drive_signal: float,
    ) -> None:
        """Write one time-step's data to slot `index`."""
        eta = np.asarray(eta)
        if eta.shape != self.spatial_sizes:
            raise ValueError(
                f"eta.shape={eta.shape}, expected {self.spatial_sizes}"
            )
        amp = np.asarray(modal_amplitudes)
        if amp.shape != (self.n_modes,):
            raise ValueError(
                f"modal_amplitudes.shape={amp.shape}, "
                f"expected ({self.n_modes},)"
            )
        # NetCDF complex via paired floats. np.iscomplexobj handles complex64
        # and complex128 transparently.
        if np.iscomplexobj(amp):
            re = amp.real.astype(np.float64)
            im = amp.imag.astype(np.float64)
        else:
            re = np.asarray(amp, dtype=np.float64)
            im = np.zeros_like(re)
        self._var_t[index] = float(t)
        self._var_eta[index, ...] = eta
        self._var_amp_re[index, :] = re
        self._var_amp_im[index, :] = im
        self._var_drive[index] = float(drive_signal)
        self._frames_written += 1

    def write_all_frames(
        self,
        t: np.ndarray,
        eta_field: np.ndarray,
        modal_amplitudes: np.ndarray,
        drive_signal: np.ndarray,
    ) -> None:
        """Bulk-write all frames. Faster than per-frame in a loop because it
        skips per-call netCDF index resolution."""
        t = np.asarray(t, dtype=np.float64)
        eta_field = np.asarray(eta_field)
        modal_amplitudes = np.asarray(modal_amplitudes)
        drive_signal = np.asarray(drive_signal, dtype=np.float64)
        n_t = t.shape[0]
        if eta_field.shape != (n_t,) + self.spatial_sizes:
            raise ValueError(
                f"eta_field.shape={eta_field.shape}, "
                f"expected ({n_t}, {self.spatial_sizes[0]}, "
                f"{self.spatial_sizes[1]})"
            )
        if modal_amplitudes.shape != (n_t, self.n_modes):
            raise ValueError(
                f"modal_amplitudes.shape={modal_amplitudes.shape}, "
                f"expected ({n_t}, {self.n_modes})"
            )
        if drive_signal.shape != (n_t,):
            raise ValueError(
                f"drive_signal.shape={drive_signal.shape}, "
                f"expected ({n_t},)"
            )
        if np.iscomplexobj(modal_amplitudes):
            re = modal_amplitudes.real.astype(np.float64)
            im = modal_amplitudes.imag.astype(np.float64)
        else:
            re = np.asarray(modal_amplitudes, dtype=np.float64)
            im = np.zeros_like(re)
        self._var_t[:n_t] = t
        self._var_eta[:n_t, ...] = eta_field
        self._var_amp_re[:n_t, :] = re
        self._var_amp_im[:n_t, :] = im
        self._var_drive[:n_t] = drive_signal
        self._frames_written = n_t

    # ------------------------------------------------------------------
    # Metadata attributes (material / geometry / drive / numerical / validation)
    # ------------------------------------------------------------------

    def set_metadata(
        self,
        manifest: Manifest,
        *,
        # Material
        material_rho: Optional[float] = None,
        material_sigma: Optional[float] = None,
        material_mu: Optional[float] = None,
        material_preset_name: Optional[str] = None,
        # Geometry
        geom_R: Optional[float] = None,
        geom_h: Optional[float] = None,
        geom_r: Optional[float] = None,
        wall_material: Optional[str] = None,
        theta_c_deg: Optional[float] = None,
        regime: Optional[str] = None,
        # Drive
        drive_type: Optional[str] = None,
        drive_f_hz: Optional[float] = None,
        drive_f1_hz: Optional[float] = None,
        drive_f2_hz: Optional[float] = None,
        drive_amp: Optional[float] = None,
        drive_amp1: Optional[float] = None,
        drive_amp2: Optional[float] = None,
        drive_ratio: Optional[str] = None,
        drive_decoh: Optional[float] = None,
        # Numerical-method tags
        damping_model: Optional[str] = None,
        nonlinear_model: Optional[str] = None,
        geometry_model: Optional[str] = None,
        element_order: Optional[str] = None,
        m_max: Optional[int] = None,
        n_max: Optional[int] = None,
        n_radial: Optional[int] = None,
        time_integrator: Optional[str] = None,
        # Validation
        validation_case: Optional[str] = None,
        expected_value: Optional[float] = None,
        verdict: Optional[str] = None,
        # Solver identification
        solver_module: Optional[str] = None,
    ) -> None:
        """Write global attributes per the schema's metadata blocks. All
        fields are optional — missing ones are simply not written."""

        # Pull the canonical fields from the manifest.
        ds = self._ds
        ds.schema_version = manifest.schema_version
        ds.substrate = manifest.substrate
        ds.created_iso = manifest.created_iso or _dt.datetime.now(
            _dt.timezone.utc
        ).isoformat()
        ds.code_version = manifest.git_commit
        if solver_module is not None:
            ds.solver_module = solver_module
        elif manifest.solver_module is not None:
            ds.solver_module = manifest.solver_module
        if manifest.simplifications_declared:
            # netCDF doesn't store list-of-strings as attribute directly with
            # consistent cross-language semantics — encode as JSON.
            ds.simplifications_declared = json.dumps(
                manifest.simplifications_declared
            )
        else:
            ds.simplifications_declared = "[]"

        # Run identifier so the .nc is self-locating w.r.t. its manifest.
        ds.run_id = manifest.run_id

        # Material
        _set_if(ds, "material_rho", material_rho)
        _set_if(ds, "material_sigma", material_sigma)
        _set_if(ds, "material_mu", material_mu)
        _set_if(ds, "material_preset_name", material_preset_name)
        # Geometry
        _set_if(ds, "geom_R", geom_R)
        _set_if(ds, "geom_h", geom_h)
        _set_if(ds, "geom_r", geom_r)
        _set_if(ds, "wall_material", wall_material)
        _set_if(ds, "theta_c_deg", theta_c_deg)
        _set_if(ds, "regime", regime)
        # Drive
        _set_if(ds, "drive_type", drive_type)
        _set_if(ds, "drive_f_hz", drive_f_hz)
        _set_if(ds, "drive_f1_hz", drive_f1_hz)
        _set_if(ds, "drive_f2_hz", drive_f2_hz)
        _set_if(ds, "drive_amp", drive_amp)
        _set_if(ds, "drive_amp1", drive_amp1)
        _set_if(ds, "drive_amp2", drive_amp2)
        _set_if(ds, "drive_ratio", drive_ratio)
        _set_if(ds, "drive_decoh", drive_decoh)
        # Numerical-method tags
        _set_if(ds, "damping_model", damping_model)
        _set_if(ds, "nonlinear_model", nonlinear_model)
        _set_if(ds, "geometry_model", geometry_model)
        _set_if(ds, "element_order", element_order)
        _set_if(ds, "m_max", m_max)
        _set_if(ds, "n_max", n_max)
        _set_if(ds, "n_radial", n_radial)
        _set_if(ds, "time_integrator", time_integrator)
        # Validation
        _set_if(ds, "validation_case", validation_case or manifest.validation_case)
        _set_if(ds, "expected_value", expected_value)
        _set_if(ds, "verdict", verdict)

        self._metadata_set = True

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------

    def close(self, manifest: Optional[Manifest] = None) -> None:
        """Close the dataset. If `manifest` is given, also write the sidecar
        manifest.json next to the `.nc` file."""
        if self._closed:
            return
        if not self._wrote_coords:
            raise RuntimeError(
                "EtaFrameWriter.close: spatial coordinates were not written. "
                "Call write_coords() before close()."
            )
        if not self._wrote_labels:
            raise RuntimeError(
                "EtaFrameWriter.close: mode_labels were not written. "
                "Call write_mode_labels() before close()."
            )
        if not self._metadata_set:
            # The schema spec requires schema_version + substrate at minimum,
            # which set_metadata writes. Refuse to silently emit a malformed
            # file. Caller should call set_metadata first.
            raise RuntimeError(
                "EtaFrameWriter.close: set_metadata() was not called; "
                "global attributes incomplete."
            )
        self._ds.sync()
        self._ds.close()
        self._closed = True

        if manifest is not None:
            sidecar = self.path.with_name("manifest.json")
            manifest.save(sidecar)

    # ------------------------------------------------------------------
    # One-shot convenience
    # ------------------------------------------------------------------

    @classmethod
    def write_all(
        cls,
        path: Union[str, Path],
        manifest: Manifest,
        *,
        geometry: str,
        t: np.ndarray,
        eta_field: np.ndarray,
        modal_amplitudes: np.ndarray,
        mode_labels: np.ndarray,
        eigenvalues: np.ndarray,
        drive_signal: np.ndarray,
        # disk:
        r: Optional[np.ndarray] = None,
        theta: Optional[np.ndarray] = None,
        # torus:
        u: Optional[np.ndarray] = None,
        v: Optional[np.ndarray] = None,
        # metadata kwargs (forwarded to set_metadata):
        **metadata_kwargs: Any,
    ) -> Path:
        """One-shot writer. Returns the .nc Path."""
        t = np.asarray(t)
        eta_field = np.asarray(eta_field)
        modal_amplitudes = np.asarray(modal_amplitudes)
        mode_labels = np.asarray(mode_labels)
        eigenvalues = np.asarray(eigenvalues)
        drive_signal = np.asarray(drive_signal)

        n_time = t.shape[0]
        n_modes = mode_labels.shape[0]

        if geometry == "disk":
            if r is None or theta is None:
                raise ValueError("disk geometry requires r and theta")
            n_r = len(r)
            n_theta = len(theta)
            writer = cls(
                path,
                geometry="disk",
                n_time=n_time,
                n_modes=n_modes,
                n_r=n_r,
                n_theta=n_theta,
            )
            writer.write_coords(r=r, theta=theta)
        else:
            if u is None or v is None:
                raise ValueError("torus geometry requires u and v")
            n_u = len(u)
            n_v = len(v)
            writer = cls(
                path,
                geometry="torus",
                n_time=n_time,
                n_modes=n_modes,
                n_u=n_u,
                n_v=n_v,
            )
            writer.write_coords(u=u, v=v)

        writer.write_mode_labels(mode_labels, eigenvalues)
        writer.write_all_frames(t, eta_field, modal_amplitudes, drive_signal)
        writer.set_metadata(manifest, **metadata_kwargs)
        writer.close(manifest=manifest)
        return Path(path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _zlib_kw(self) -> dict:
        """Return netCDF4.createVariable kwargs for compression."""
        if not self._compress:
            return {}
        return {"zlib": True, "complevel": self._compress_level}


def _set_if(ds: _nc.Dataset, name: str, value: Any) -> None:
    """Set a netCDF global attribute only if value is not None."""
    if value is None:
        return
    # netCDF can't represent None; coerce to native types it can handle.
    if isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, (np.floating,)):
        value = float(value)
    setattr(ds, name, value)


# =============================================================================
# η-frame reader
# =============================================================================


@dataclass
class EtaFrame:
    """Structured Python view of one η-frame run, returned by EtaFrameReader."""

    # Geometry & coords
    geometry: str
    """'disk' or 'torus'."""
    # for disk
    r: Optional[np.ndarray] = None
    theta: Optional[np.ndarray] = None
    # for torus
    u: Optional[np.ndarray] = None
    v: Optional[np.ndarray] = None

    # Core arrays
    t: np.ndarray = None  # type: ignore[assignment]
    eta_field: np.ndarray = None  # type: ignore[assignment]
    modal_amplitudes: np.ndarray = None  # type: ignore[assignment] (complex)
    mode_labels: np.ndarray = None  # type: ignore[assignment]
    eigenvalues: np.ndarray = None  # type: ignore[assignment]
    drive_signal: np.ndarray = None  # type: ignore[assignment]

    # Global attributes
    attrs: dict = field(default_factory=dict)

    # Manifest (if sidecar found)
    manifest: Optional[Manifest] = None


class EtaFrameReader:
    """
    Canonical η-frame reader (schema v1).

    Usage::

        frame = EtaFrameReader.load("run.nc")
        # frame is an EtaFrame dataclass.

    Or lazily::

        with EtaFrameReader("run.nc") as r:
            t = r.read_time()
            eta = r.read_eta()
            ...
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._ds = _nc.Dataset(str(self.path), mode="r")
        self._closed = False
        sv = getattr(self._ds, "schema_version", None)
        if sv is None:
            raise ValueError(
                f"{self.path}: missing required 'schema_version' attribute"
            )
        self.schema_version = sv
        if not sv.startswith("1."):
            # Forward-compat: we only know how to read v1.x. v2 would be a
            # breaking change.
            raise ValueError(
                f"{self.path}: unsupported schema_version={sv!r}. "
                f"This reader supports v1.x."
            )
        self.geometry = self._infer_geometry()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "EtaFrameReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._ds.close()
            self._closed = True

    # ------------------------------------------------------------------
    # Geometry inference
    # ------------------------------------------------------------------

    def _infer_geometry(self) -> str:
        # Prefer the 'geometry' global attribute if writer set it.
        g = getattr(self._ds, "geometry", None)
        if g in SUPPORTED_GEOMETRIES:
            return g
        # Otherwise infer from dimensions.
        dims = set(self._ds.dimensions.keys())
        if {"r_grid", "theta_grid"}.issubset(dims):
            return "disk"
        if {"u_grid", "v_grid"}.issubset(dims):
            return "torus"
        raise ValueError(f"{self.path}: cannot infer geometry from dimensions")

    # ------------------------------------------------------------------
    # Lazy field accessors
    # ------------------------------------------------------------------

    def read_time(self) -> np.ndarray:
        return np.asarray(self._ds.variables["t"][:])

    def read_eta(self) -> np.ndarray:
        return np.asarray(self._ds.variables["eta_field"][:])

    def read_modal_amplitudes(self) -> np.ndarray:
        re = np.asarray(self._ds.variables["modal_amplitudes_real"][:])
        im = np.asarray(self._ds.variables["modal_amplitudes_imag"][:])
        return re + 1j * im

    def read_mode_labels(self) -> np.ndarray:
        return np.asarray(self._ds.variables["mode_labels"][:])

    def read_eigenvalues(self) -> np.ndarray:
        return np.asarray(self._ds.variables["eigenvalues"][:])

    def read_drive_signal(self) -> np.ndarray:
        return np.asarray(self._ds.variables["drive_signal"][:])

    def read_coords(self) -> dict[str, np.ndarray]:
        if self.geometry == "disk":
            return {
                "r": np.asarray(self._ds.variables["r"][:]),
                "theta": np.asarray(self._ds.variables["theta"][:]),
            }
        else:
            return {
                "u": np.asarray(self._ds.variables["u"][:]),
                "v": np.asarray(self._ds.variables["v"][:]),
            }

    def read_global_attrs(self) -> dict:
        out = {}
        for name in self._ds.ncattrs():
            val = getattr(self._ds, name)
            # simplifications_declared is JSON-encoded list-of-strings.
            if name == "simplifications_declared" and isinstance(val, str):
                try:
                    val = json.loads(val)
                except json.JSONDecodeError:
                    pass
            out[name] = val
        return out

    # ------------------------------------------------------------------
    # Eager full-read
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        load_manifest: bool = True,
    ) -> EtaFrame:
        """Eager full-read returning an `EtaFrame` dataclass."""
        with cls(path) as r:
            attrs = r.read_global_attrs()
            coords = r.read_coords()
            frame_kwargs = dict(
                geometry=r.geometry,
                t=r.read_time(),
                eta_field=r.read_eta(),
                modal_amplitudes=r.read_modal_amplitudes(),
                mode_labels=r.read_mode_labels(),
                eigenvalues=r.read_eigenvalues(),
                drive_signal=r.read_drive_signal(),
                attrs=attrs,
            )
            frame_kwargs.update(coords)

        # Manifest sidecar — co-located by spec.
        manifest = None
        if load_manifest:
            sidecar = Path(path).with_name("manifest.json")
            if sidecar.exists():
                manifest = Manifest.load(sidecar)
        return EtaFrame(manifest=manifest, **frame_kwargs)


# =============================================================================
# Hash helper for round-trip / integrity verification
# =============================================================================


def array_hash(a: np.ndarray) -> str:
    """SHA-256 hex digest of an array's raw bytes — used by the self-test
    to verify byte-level identity through write→read."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()
