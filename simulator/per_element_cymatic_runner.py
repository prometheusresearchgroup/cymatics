#!/usr/bin/env python3
"""
per_element_cymatic_runner.py — Sweep all 118 elements through the 3-piece
cymatic suite (Substrate A torus, Substrate B Faraday composite, Substrate C
liquid disk) with per-element drive frequencies from cipher's
per_element_signatures.csv.

Each element gets a `cymatics/` subfolder under its existing element folder
in /Time Ledger Theory/Cipher/v13/analyses/elements/{Z_sym}/, with one
sub-subfolder per substrate containing:
  - INDEX.txt
  - config.json (run parameters)
  - summary.json (observables)
  - frames/ (per-time-step images for slide cascade or animation source)
  - animation.mp4 (24fps cinematic, for Substrate B and C only)
  - eta_field.npz (raw data preserved for re-analysis)

Usage:
  # Run all 118 elements for substrate A + B locally (single-process)
  python3 per_element_cymatic_runner.py --substrates AB

  # Run all elements for substrate C only (on BOX-2)
  python3 per_element_cymatic_runner.py --substrates C

  # Run a single element across all substrates
  python3 per_element_cymatic_runner.py --substrates ABC --only-Z 1

Geometry / material parameters are LOCKED:
  - Substrate A + B: torus R_major=0.08 m, R_minor=0.015 m, depth=0.020 m, water
    (matches cipher_element_toroidal_signature.py which generated
     per_element_signatures.csv).
  - Substrate C: disk R=0.02 m, h=0.010 m, water (substrate_c default).

Drive frequencies: per-element f_drive_Hz from
  /Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.csv

Output root: /Time Ledger Theory/Cipher/v13/analyses/elements/{Z:03d}_{symbol}/cymatics/

Pre-reg: cipher's per-element drive freqs are LOCKED; cymatic substrate dynamics
report what they produce; cipher-vocabulary observables (dominant m, peak count,
symmetry order) are reported as data, NOT pre-judged.

Author: Claude, 2026-05-25
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# Path to the Applications/Cymatics package (the substrates live here)
TLT_CYMATICS_DIR = Path("/root/rhetroiluso/Time Ledger Theory/Applications/Cymatics")
# Path to per_element_signatures.csv
SIG_CSV_PATH = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.csv")
# Path to the elements folder (where per-element outputs land)
ELEMENTS_ROOT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/elements")

# Add cymatic_discovery_simulator package to sys.path. Two possible locations:
#  1. Local dev: /root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts/
#  2. Hetzner deploy: /root/cymatic_runner/
GWC_SCRIPTS_DIR_LOCAL = Path("/root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts")
GWC_SCRIPTS_DIR_HETZNER = Path("/root/cymatic_runner")
for candidate in (GWC_SCRIPTS_DIR_LOCAL, GWC_SCRIPTS_DIR_HETZNER):
    if (candidate / "cymatic_discovery_simulator").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break
# Also add the inner scripts dir so substrate files can import _v13_common
for candidate in (GWC_SCRIPTS_DIR_LOCAL, GWC_SCRIPTS_DIR_HETZNER):
    inner = candidate / "cymatic_discovery_simulator"
    if inner.is_dir() and str(inner) not in sys.path:
        sys.path.insert(0, str(inner))
        break


# =============================================================================
# LOCKED geometry / material parameters
# =============================================================================

TORUS_R_MAJOR = 0.08    # m (matches cipher_element_toroidal_signature)
TORUS_R_MINOR = 0.015   # m
TORUS_DEPTH = 0.020     # m (water depth on torus surface)

DISK_R = 0.02           # m (Substrate C default)
DISK_H = 0.010          # m

# Common simulation parameters
T_END_S = 8.0           # 8 seconds — enough for parametric resonance to develop
DT_S = 0.002            # 2 ms (4000 steps total)
M_U_MAX = 12            # mode catalog cutoff (manageable compute)
M_V_MAX = 5
N_RADIAL = 64           # disk polar grid
N_AZIMUTHAL = 128
GAMMA_PER_OMEGA = 0.02
INITIAL_NOISE = 1e-6
SEED = 1

# Output / rendering parameters
SLIDE_FRAMES = 30       # Substrate A slide cascade frame count
ANIM_FPS = 24           # Substrate B + C animation fps (cinematic)
ANIM_FRAMES_B = 240     # 10 seconds animation @ 24fps
ANIM_FRAMES_C = 240
IMAGE_SIZE = (800, 800)   # pixel resolution for individual frames


# =============================================================================
# Element data loading
# =============================================================================

@dataclass
class ElementSignature:
    Z: int
    symbol: str
    period: int
    block: str
    n_shells: int
    n_modes: int
    f_drive_list: list   # sorted list of unique f_drive_Hz values
    shell_list: list

    @property
    def folder_name(self) -> str:
        return f"{self.Z:03d}_{self.symbol}"

    @property
    def output_dir(self) -> Path:
        return ELEMENTS_ROOT / self.folder_name / "cymatics"


def load_element_signatures(csv_path: Optional[Path] = None) -> list:
    """Load per_element_signatures.csv into ElementSignature list."""
    if csv_path is None:
        csv_path = SIG_CSV_PATH   # read module-global at call time
    elements = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                # f_drive_list stored as Python list repr in CSV
                f_drive_list = json.loads(row["unique_f_drive_Hz"].replace("'", '"'))
            except Exception:
                f_drive_list = []
            shells = row["shell_list"].split(";") if row["shell_list"] else []
            elements.append(ElementSignature(
                Z=int(row["Z"]),
                symbol=row["symbol"],
                period=int(row["period"]),
                block=row["block"],
                n_shells=int(row["n_shells"]),
                n_modes=int(row["n_modes"]),
                f_drive_list=sorted(set(f_drive_list)),
                shell_list=shells,
            ))
    return elements


# =============================================================================
# Substrate A runner (2D torus Faraday, slide cascade)
# =============================================================================

def run_substrate_a_for_element(elem: ElementSignature) -> dict:
    """Run Substrate A at each element's drive frequency. Returns summary."""
    from cymatic_discovery_simulator.substrate_a_torus_faraday import (
        SimulationConfig, run_substrate_a,
    )
    from cymatic_discovery_simulator.geometry import TorusGeometry
    from cymatic_discovery_simulator.drives import SingleFreqDriveSpec

    out_dir = elem.output_dir / "substrate_a_2d_torus"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    # Use the cipher-locked torus geometry (matches per_element_signatures derivation)
    # R_major=0.08 m, R_minor=0.015 m → r/R = 0.1875 → alpha = atan((R-r)/r) ≈ 74.7° in
    # Option-A convention, but for substrate_a we use the from_explicit construction
    # Construct from explicit (alpha, R, r, depth). alpha computed from r/R per Option A.
    import math as _math
    r_over_R = TORUS_R_MINOR / TORUS_R_MAJOR
    alpha_rad = _math.atan((1.0 / r_over_R) - 1.0)
    alpha_deg = _math.degrees(alpha_rad)
    geometry = TorusGeometry(
        alpha_deg=alpha_deg,
        R=TORUS_R_MAJOR,
        r=TORUS_R_MINOR,
        depth_h=TORUS_DEPTH,
    )

    per_freq_results = []
    for freq_idx, f_drive_hz in enumerate(elem.f_drive_list):
        run_label = f"f{freq_idx:02d}_{f_drive_hz:.2f}Hz"
        # Single-frequency drive at the cipher-derived element resonance
        drive = SingleFreqDriveSpec(f_hz=f_drive_hz, amp=0.5)

        config = SimulationConfig(
            geometry=geometry, drive=drive,
            t_end_s=T_END_S, dt_s=DT_S,
            n_u=128, n_v=32,
            m_u_max=M_U_MAX, m_v_max=M_V_MAX,
            gamma_per_omega=GAMMA_PER_OMEGA,
            initial_noise_amp=INITIAL_NOISE,
            seed=SEED,
            saturation="cubic",  # Phase 2 nonlinear saturation
        )

        try:
            out = run_substrate_a(config)
        except Exception as exc:
            per_freq_results.append({
                "freq_idx": freq_idx, "f_drive_hz": f_drive_hz,
                "status": "ERROR", "error": str(exc),
            })
            continue

        # Save eta field + render slide cascade
        eta_npz_path = out_dir / f"{run_label}_eta.npz"
        _save_eta_data(out, eta_npz_path)

        slide_frames = _render_slide_cascade(out, frames_dir, run_label, SLIDE_FRAMES)

        result_summary = {
            "freq_idx": freq_idx,
            "f_drive_hz": f_drive_hz,
            "run_label": run_label,
            "status": "OK",
            "dominant_m_u": int(out.symmetry.dominant_m) if hasattr(out.symmetry, "dominant_m") else None,
            "peak_arrangement": getattr(out.peak, "toroidal_arrangement", None),
            "ngon_residual": float(getattr(out.peak, "ngon_residual_mean", 0)) if hasattr(out.peak, "ngon_residual_mean") else None,
            "dominant_oam_l": int(getattr(out.radiation, "dominant_oam_l", 0)) if hasattr(out.radiation, "dominant_oam_l") else None,
            "n_slide_frames": slide_frames,
            "eta_npz_path": str(eta_npz_path.relative_to(out_dir)),
        }
        per_freq_results.append(result_summary)

    summary = {
        "Z": elem.Z, "symbol": elem.symbol, "block": elem.block, "period": elem.period,
        "substrate": "A_2d_torus",
        "geometry": {"R_major": TORUS_R_MAJOR, "R_minor": TORUS_R_MINOR, "depth": TORUS_DEPTH, "type": "torus"},
        "material": "water",
        "n_drive_freqs": len(elem.f_drive_list),
        "per_freq_results": per_freq_results,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    _write_index_txt(out_dir, elem, "Substrate A — 2D torus Faraday", len(per_freq_results))

    return summary


def run_substrate_b_for_element(elem: ElementSignature) -> dict:
    """Run Substrate B (Faraday two-freq + nonlinear) for each element."""
    from cymatic_discovery_simulator.substrate_a_torus_faraday import (
        SimulationConfig, run_substrate_a,
    )
    from cymatic_discovery_simulator.geometry import TorusGeometry
    from cymatic_discovery_simulator.drives import TwoFrequencyDriveSpec

    out_dir = elem.output_dir / "substrate_b_faraday_composite"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    import math as _math
    r_over_R = TORUS_R_MINOR / TORUS_R_MAJOR
    alpha_rad = _math.atan((1.0 / r_over_R) - 1.0)
    alpha_deg = _math.degrees(alpha_rad)
    geometry = TorusGeometry(
        alpha_deg=alpha_deg, R=TORUS_R_MAJOR, r=TORUS_R_MINOR, depth_h=TORUS_DEPTH,
    )

    per_freq_results = []
    for freq_idx, f_drive_hz in enumerate(elem.f_drive_list):
        # Edwards-Fauve 3:2 composite drive at each cipher resonance.
        # f2 = (3/2)·f1 expressed via m_ratio=3, n_ratio=2 (TwoFrequencyDriveSpec convention)
        f1 = f_drive_hz
        f2 = f_drive_hz * (3.0 / 2.0)
        run_label = f"f{freq_idx:02d}_composite_{f_drive_hz:.2f}Hz_{f2:.2f}Hz"
        drive = TwoFrequencyDriveSpec(
            f1_hz=f1, m_ratio=3, n_ratio=2,
            amp1=0.3, amp2=0.3,
            phase1_rad=0.0, phase2_rad=0.0,
        )

        config = SimulationConfig(
            geometry=geometry, drive=drive,
            t_end_s=T_END_S, dt_s=DT_S,
            n_u=128, n_v=32,
            m_u_max=M_U_MAX, m_v_max=M_V_MAX,
            gamma_per_omega=GAMMA_PER_OMEGA,
            initial_noise_amp=INITIAL_NOISE,
            seed=SEED,
            saturation="cubic",  # Phase 2 nonlinear required for quasipatterns
        )

        try:
            out = run_substrate_a(config)
        except Exception as exc:
            per_freq_results.append({
                "freq_idx": freq_idx, "f_drive_hz": f_drive_hz,
                "status": "ERROR", "error": str(exc),
            })
            continue

        eta_npz_path = out_dir / f"{run_label}_eta.npz"
        _save_eta_data(out, eta_npz_path)

        # Build full animation frames for Substrate B
        anim_frames = _render_animation_frames(out, frames_dir, run_label, ANIM_FRAMES_B)
        anim_mp4_path = out_dir / f"{run_label}_animation.mp4"
        _build_mp4_from_frames(frames_dir, run_label, anim_mp4_path, ANIM_FPS)

        result_summary = {
            "freq_idx": freq_idx,
            "f_drive_hz_f1": f1, "f_drive_hz_f2": f2,
            "composite_ratio": "3:2",
            "run_label": run_label,
            "status": "OK",
            "dominant_m_u": int(out.symmetry.dominant_m) if hasattr(out.symmetry, "dominant_m") else None,
            "peak_arrangement": getattr(out.peak, "toroidal_arrangement", None),
            "ngon_residual": float(getattr(out.peak, "ngon_residual_mean", 0)) if hasattr(out.peak, "ngon_residual_mean") else None,
            "dominant_oam_l": int(getattr(out.radiation, "dominant_oam_l", 0)) if hasattr(out.radiation, "dominant_oam_l") else None,
            "n_animation_frames": anim_frames,
            "animation_mp4": str(anim_mp4_path.relative_to(out_dir)),
            "eta_npz_path": str(eta_npz_path.relative_to(out_dir)),
        }
        per_freq_results.append(result_summary)

    summary = {
        "Z": elem.Z, "symbol": elem.symbol, "block": elem.block, "period": elem.period,
        "substrate": "B_faraday_composite",
        "drive": {"kind": "two_freq", "ratio": "3:2"},
        "geometry": {"R_major": TORUS_R_MAJOR, "R_minor": TORUS_R_MINOR, "depth": TORUS_DEPTH, "type": "torus"},
        "material": "water",
        "n_drive_freqs": len(elem.f_drive_list),
        "per_freq_results": per_freq_results,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    _write_index_txt(out_dir, elem, "Substrate B — Faraday two-freq composite (3:2)", len(per_freq_results))

    return summary


def run_substrate_c_for_element(elem: ElementSignature) -> dict:
    """Run Substrate C (liquid cymatic on disk vessel) for each element."""
    from cymatic_discovery_simulator.substrate_c_liquid_cymatic import (
        LiquidSimConfig, run_substrate_c,
    )
    from cymatic_discovery_simulator.substrate_c_liquid_cymatic import get_material, VesselGeometry
    from cymatic_discovery_simulator.drives import SingleFreqDriveSpec

    out_dir = elem.output_dir / "substrate_c_liquid_disk"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    material = get_material("water")
    vessel = VesselGeometry(R=DISK_R, h=DISK_H)

    per_freq_results = []
    for freq_idx, f_drive_hz in enumerate(elem.f_drive_list):
        run_label = f"f{freq_idx:02d}_{f_drive_hz:.2f}Hz"
        drive = SingleFreqDriveSpec(f_hz=f_drive_hz, amp=4.0)  # 4 m/s² ≈ 0.4g

        config = LiquidSimConfig(
            material=material,
            vessel=vessel,
            drive=drive,
            t_end_s=T_END_S,
            dt_s=DT_S,
            m_max=M_U_MAX,
            n_max=M_V_MAX,
            initial_noise_amp=INITIAL_NOISE,
            seed=SEED,
            saturation="cubic",
        )

        try:
            out = run_substrate_c(config)
        except Exception as exc:
            per_freq_results.append({
                "freq_idx": freq_idx, "f_drive_hz": f_drive_hz,
                "status": "ERROR", "error": str(exc),
            })
            continue

        eta_npz_path = out_dir / f"{run_label}_eta.npz"
        _save_eta_data_liquid(out, eta_npz_path)

        anim_frames = _render_animation_frames_liquid(out, frames_dir, run_label, ANIM_FRAMES_C)
        anim_mp4_path = out_dir / f"{run_label}_animation.mp4"
        _build_mp4_from_frames(frames_dir, run_label, anim_mp4_path, ANIM_FPS)

        result_summary = {
            "freq_idx": freq_idx,
            "f_drive_hz": f_drive_hz,
            "run_label": run_label,
            "status": "OK",
            "dominant_m": _safe_int(getattr(out, "dominant_m", None)),
            "n_modes_active": _safe_int(getattr(out, "n_modes_active", None)),
            "n_animation_frames": anim_frames,
            "animation_mp4": str(anim_mp4_path.relative_to(out_dir)),
            "eta_npz_path": str(eta_npz_path.relative_to(out_dir)),
        }
        per_freq_results.append(result_summary)

    summary = {
        "Z": elem.Z, "symbol": elem.symbol, "block": elem.block, "period": elem.period,
        "substrate": "C_liquid_disk",
        "geometry": {"R_disk": DISK_R, "h": DISK_H, "type": "disk"},
        "material": "water",
        "geometry_note": "Disk vessel (substrate-C default) — DIFFERS from cipher-locked torus of substrate A+B. Drive freq from cipher (torus-derived) applied to disk to test whether cipher's per-element drive frequency produces consistent element-identifying patterns across vessel topologies.",
        "n_drive_freqs": len(elem.f_drive_list),
        "per_freq_results": per_freq_results,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    _write_index_txt(out_dir, elem, "Substrate C — liquid cymatic on disk", len(per_freq_results))

    return summary


# =============================================================================
# Helpers — data save + visualization
# =============================================================================

def _safe_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _save_eta_data(out, npz_path: Path) -> None:
    """Save Substrate A/B output to npz.

    Substrate A's RunOutput exposes state.A_history (modal amp time series)
    and eta_uv_avg (time-averaged |η|²). We save both plus modal catalog.
    """
    payload = {}
    state = getattr(out, "state", None)
    if state is not None:
        # Modal amplitude time history
        if state.A_history:
            payload["A_history"] = np.array(state.A_history)
        if state.t_history:
            payload["t_history"] = np.array(state.t_history)
        # Mode catalog (m_u, m_v, k, omega per mode)
        if state.catalog:
            payload["mode_labels"] = np.array([[e.m_u, e.m_v] for e in state.catalog])
            payload["mode_k"] = np.array([e.k for e in state.catalog])
    if hasattr(out, "eta_uv_avg"):
        payload["eta_uv_avg"] = np.asarray(out.eta_uv_avg)
    if hasattr(out, "u_grid"):
        payload["u_grid"] = np.asarray(out.u_grid)
    if hasattr(out, "v_grid"):
        payload["v_grid"] = np.asarray(out.v_grid)
    np.savez_compressed(npz_path, **payload)


def _reconstruct_eta_at_time(state, A_at_t, n_u: int, n_v: int):
    """Reconstruct η(u, v) from a single A snapshot."""
    import math
    u_grid = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False)
    v_grid = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
    U, V = np.meshgrid(u_grid, v_grid, indexing="ij")
    eta = np.zeros_like(U, dtype=float)
    for entry, amp in zip(state.catalog, A_at_t):
        if abs(amp) < 1e-18:
            continue
        eta += amp * np.cos(entry.m_u * U + entry.m_v * V)
    return eta


def _save_eta_data_liquid(out, npz_path: Path) -> None:
    """Save Substrate C LiquidRunOutput to npz."""
    payload = {}
    state = getattr(out, "state", None)
    if state is not None:
        if state.A_history:
            payload["A_history"] = np.array(state.A_history)
        if state.t_history:
            payload["t_history"] = np.array(state.t_history)
        if state.catalog:
            # DiskMode has m, n, k (and Bessel basis info)
            payload["mode_labels"] = np.array([[d.m, d.n] for d in state.catalog])
    if hasattr(out, "eta_avg_sq"):
        payload["eta_avg_sq"] = np.asarray(out.eta_avg_sq)
    if hasattr(out, "r_grid"):
        payload["r_grid"] = np.asarray(out.r_grid)
    if hasattr(out, "theta_grid"):
        payload["theta_grid"] = np.asarray(out.theta_grid)
    if hasattr(out, "modal_m_spectrum"):
        payload["modal_m_spectrum"] = np.asarray(out.modal_m_spectrum)
    np.savez_compressed(npz_path, **payload)


def _reconstruct_eta_polar_at_time(state, A_at_t, r_grid, theta_grid):
    """Reconstruct eta(r, theta) at a single time from modal amps + DiskMode basis."""
    from scipy.special import jn
    R_grid, T_grid = np.meshgrid(r_grid, theta_grid, indexing="ij")
    eta = np.zeros_like(R_grid, dtype=float)
    R_max = r_grid[-1] if len(r_grid) > 0 else 0.02
    for entry, amp in zip(state.catalog, A_at_t):
        if abs(amp) < 1e-18:
            continue
        # DiskMode has m, n, k (Bessel zero index → wavenumber)
        m = entry.m
        k_mn = entry.k  # 1/m
        radial = jn(m, k_mn * R_grid)
        angular = np.cos(m * T_grid)
        eta += amp * radial * angular
    return eta


def _render_slide_cascade(out, frames_dir: Path, run_label: str, n_frames: int) -> int:
    """Render N slides at evenly-spaced timepoints for Substrate A.

    Reconstructs eta(u, v) at each chosen time using state.A_history.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        state = getattr(out, "state", None)
        if state is None or not state.A_history:
            return 0
        n_u, n_v = 128, 64
        n_t = len(state.A_history)
        if n_t == 0:
            return 0
        indices = np.linspace(0, n_t - 1, min(n_frames, n_t)).astype(int)

        # Precompute vmax across selected frames
        sample_etas = [
            _reconstruct_eta_at_time(state, state.A_history[k], n_u, n_v)
            for k in indices
        ]
        vmax = max(float(np.abs(e).max()) for e in sample_etas) or 1e-6

        for k_out, (k_t, eta_kt) in enumerate(zip(indices, sample_etas)):
            t_val = state.t_history[k_t] if state.t_history else float(k_t)
            fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
            im = ax.imshow(eta_kt.T, cmap="seismic", aspect="auto",
                          vmin=-vmax, vmax=vmax, origin="lower",
                          extent=[0, 2 * np.pi, 0, 2 * np.pi])
            ax.set_title(f"{run_label} — slide {k_out:02d}/{len(indices)-1}  (t={t_val:.3f}s)")
            ax.set_xlabel("u (toroidal)")
            ax.set_ylabel("v (poloidal)")
            plt.colorbar(im, ax=ax, label="η (m)")
            plt.tight_layout()
            fig.savefig(frames_dir / f"{run_label}_slide_{k_out:03d}.png", dpi=100)
            plt.close(fig)
        return len(indices)
    except Exception:
        traceback.print_exc()
        return 0


def _render_animation_frames(out, frames_dir: Path, run_label: str, n_frames: int) -> int:
    """Render N frames evenly across simulation for Substrate B."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        state = getattr(out, "state", None)
        if state is None or not state.A_history:
            return 0
        n_u, n_v = 128, 64
        n_t = len(state.A_history)
        if n_t == 0:
            return 0
        indices = np.linspace(0, n_t - 1, min(n_frames, n_t)).astype(int)

        # Precompute vmax across selected frames
        sample_etas = [
            _reconstruct_eta_at_time(state, state.A_history[k], n_u, n_v)
            for k in indices
        ]
        vmax = max(float(np.abs(e).max()) for e in sample_etas) or 1e-6

        for k_out, eta_kt in enumerate(sample_etas):
            fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
            im = ax.imshow(eta_kt.T, cmap="seismic", aspect="auto",
                          vmin=-vmax, vmax=vmax, origin="lower",
                          extent=[0, 2 * np.pi, 0, 2 * np.pi])
            ax.axis("off")
            plt.tight_layout(pad=0)
            fig.savefig(frames_dir / f"{run_label}_frame_{k_out:04d}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
        return len(indices)
    except Exception:
        traceback.print_exc()
        return 0


def _render_animation_frames_liquid(out, frames_dir: Path, run_label: str, n_frames: int) -> int:
    """Render N frames for Substrate C (liquid disk).

    Reconstructs eta(r, theta) at each timestep from state.A_history using
    the DiskMode Bessel basis.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        state = getattr(out, "state", None)
        if state is None or not state.A_history:
            return 0
        r_grid = getattr(out, "r_grid", None)
        theta_grid = getattr(out, "theta_grid", None)
        if r_grid is None or theta_grid is None:
            return 0
        n_t = len(state.A_history)
        if n_t == 0:
            return 0
        indices = np.linspace(0, n_t - 1, min(n_frames, n_t)).astype(int)

        # Precompute etas + vmax
        sample_etas = [
            _reconstruct_eta_polar_at_time(state, state.A_history[k], r_grid, theta_grid)
            for k in indices
        ]
        vmax = max(float(np.abs(e).max()) for e in sample_etas) or 1e-6

        for k_out, eta_pt in enumerate(sample_etas):
            fig, ax = plt.subplots(figsize=(8, 8), dpi=100, subplot_kw=dict(projection="polar"))
            T_grid_p, R_grid_p = np.meshgrid(theta_grid, r_grid, indexing="ij")
            # eta_pt has shape (n_r, n_theta); transpose for polar (theta, r)
            im = ax.pcolormesh(T_grid_p, R_grid_p, eta_pt.T,
                              cmap="seismic", vmin=-vmax, vmax=vmax, shading="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            plt.tight_layout(pad=0)
            fig.savefig(frames_dir / f"{run_label}_frame_{k_out:04d}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
        return len(indices)
    except Exception:
        traceback.print_exc()
        return 0


def _build_mp4_from_frames(frames_dir: Path, run_label: str, mp4_path: Path, fps: int) -> bool:
    """Use ffmpeg to assemble PNG frames into MP4 animation.

    Includes scale filter to force even pixel dimensions (libx264 requirement).
    """
    import subprocess
    import shutil
    if shutil.which("ffmpeg") is None:
        return False
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-framerate", str(fps),
            "-pattern_type", "glob",
            "-i", str(frames_dir / f"{run_label}_frame_*.png"),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(mp4_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        return mp4_path.is_file() and mp4_path.stat().st_size > 0
    except Exception:
        return False


def _write_index_txt(out_dir: Path, elem: ElementSignature, substrate_label: str, n_freqs: int) -> None:
    """Write per-substrate INDEX.txt for navigation."""
    lines = [
        "=" * 72,
        f"Element {elem.Z:03d} {elem.symbol} — {substrate_label}",
        "=" * 72,
        "",
        f"Generated by per_element_cymatic_runner.py at {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"Element: Z={elem.Z}, symbol={elem.symbol}, period={elem.period}, block={elem.block}",
        f"Drive frequencies tested ({n_freqs}): {elem.f_drive_list}",
        "",
        "Files:",
        "  summary.json       — observables per drive frequency",
        "  frames/            — rendered images (PNG slides or animation source)",
        "  *_eta.npz          — raw eta field data preserved",
        "  *.mp4 (B + C only) — 24fps cinematic animation",
        "",
        "Cipher-consistency: drive frequencies sourced from",
        "  cipher_element_toroidal_signature/per_element_signatures.csv",
        "",
        "=" * 72,
    ]
    (out_dir / "INDEX.txt").write_text("\n".join(lines))


# =============================================================================
# Top-level orchestration
# =============================================================================

def run_sweep(substrates: str, only_Z: Optional[int] = None,
              start_Z: Optional[int] = None, end_Z: Optional[int] = None,
              verbose: bool = True) -> dict:
    """Run the requested substrate(s) across all (or one) elements."""
    elements = load_element_signatures()
    if only_Z is not None:
        elements = [e for e in elements if e.Z == only_Z]
        if not elements:
            print(f"No element with Z={only_Z} in signature CSV", file=sys.stderr)
            return {}
    if start_Z is not None:
        elements = [e for e in elements if e.Z >= start_Z]
    if end_Z is not None:
        elements = [e for e in elements if e.Z <= end_Z]

    substrate_runners = {
        "A": run_substrate_a_for_element,
        "B": run_substrate_b_for_element,
        "C": run_substrate_c_for_element,
    }

    overall_summary = {"total_elements": len(elements), "substrates": substrates, "results": []}

    for elem in elements:
        elem_results = {"Z": elem.Z, "symbol": elem.symbol, "n_freqs": len(elem.f_drive_list),
                       "substrate_results": {}}
        for s in substrates:
            if s not in substrate_runners:
                continue
            if verbose:
                t0 = time.time()
                print(f"[{elem.Z:03d} {elem.symbol}] running Substrate {s} ({len(elem.f_drive_list)} freqs)...",
                      flush=True)
            try:
                s_summary = substrate_runners[s](elem)
                elem_results["substrate_results"][s] = {
                    "status": "OK",
                    "n_freqs_completed": len(s_summary.get("per_freq_results", [])),
                    "elapsed_s": time.time() - t0 if verbose else None,
                }
                if verbose:
                    print(f"  ✓ Substrate {s} OK ({time.time() - t0:.1f}s)", flush=True)
            except Exception as exc:
                elem_results["substrate_results"][s] = {
                    "status": "ERROR",
                    "error": str(exc),
                }
                if verbose:
                    print(f"  ✗ Substrate {s} ERROR: {exc}", flush=True)
                    traceback.print_exc()
        overall_summary["results"].append(elem_results)

    overall_summary_path = ELEMENTS_ROOT / f"_cymatic_sweep_summary_{substrates}_{int(time.time())}.json"
    with overall_summary_path.open("w") as f:
        json.dump(overall_summary, f, indent=2)
    print(f"\nSweep complete. Overall summary: {overall_summary_path}", flush=True)
    return overall_summary


def main():
    global ELEMENTS_ROOT
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--substrates", default="AB",
                   help="String of substrate letters to run: 'A', 'B', 'C', or combinations (e.g. 'AB', 'ABC').")
    p.add_argument("--only-Z", type=int, default=None,
                   help="Run only the element with this Z (for testing).")
    p.add_argument("--start-Z", type=int, default=None,
                   help="Resume from this Z (inclusive). Skip elements with Z < start-Z.")
    p.add_argument("--end-Z", type=int, default=None,
                   help="Stop after this Z (inclusive). Skip elements with Z > end-Z.")
    p.add_argument("--output-root", type=Path, default=None,
                   help="Output root for per-element cymatics folders. "
                        "Default: canonical TLT corpus path. Use this to write to /tmp on Hetzner.")
    p.add_argument("--signatures-csv", type=Path, default=None,
                   help="Override path to per_element_signatures.csv (for cases where it's not at the canonical TLT path).")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    if args.output_root:
        ELEMENTS_ROOT = args.output_root
        ELEMENTS_ROOT.mkdir(parents=True, exist_ok=True)
    if args.signatures_csv:
        global SIG_CSV_PATH
        SIG_CSV_PATH = args.signatures_csv
    run_sweep(args.substrates.upper(), only_Z=args.only_Z,
              start_Z=args.start_Z, end_Z=args.end_Z, verbose=not args.quiet)


if __name__ == "__main__":
    main()
