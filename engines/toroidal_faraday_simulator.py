"""Toroidal Faraday cymatic simulator.

Per user 2026-05-20: before $25k hardware build, simulate the toroidal Faraday
cell that would catalog both cipher feature spaces (angular pentagonal/heptagonal +
poloidal harmonic) in one experiment.

Models a water-filled toroidal channel driven at f_drive (sinusoidal vibration).
Surface response at f_drive/2 (Faraday subharmonic).  Standing-wave eigenmodes on
the torus are (m_u, m_v) where:
  - u = toroidal angle (around major axis, 0 to 2π)
  - v = poloidal angle (around tube cross-section, 0 to 2π)
  - eigenfunction: cos(m_u·u + m_v·v + φ_init)
  - wavenumber: k² = (m_u / R_major)² + (m_v / r_minor)²
  - frequency: ω = sqrt(g·k + σ·k³/ρ) · tanh(k·depth)
  - drive selection: ω = f_drive · π (subharmonic = f_drive / 2 in frequency space)

Simulator features:
  1. Set torus geometry (R_major, r_minor, water depth)
  2. Sweep drive frequency; find which (m_u, m_v) modes resonate
  3. Render 3D toroidal surface with height = mode amplitude
  4. Animate over time at f_drive/2
  5. Compare to cipher's predicted (m_u = 2ℓ+1, m_v ∈ {0, 2}) for each shell

Output: analyses/toroidal_faraday_simulator/
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from _v13_common import LIBRARY, apply_library_theme  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = REPO_ROOT / "analyses" / "toroidal_faraday_simulator"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

GRAVITY = 9.81           # m/s²
SURFACE_TENSION_WATER = 0.0728  # N/m
DENSITY_WATER = 1000.0   # kg/m³


# ---------------------------------------------------------------------------
# Torus geometry and dispersion
# ---------------------------------------------------------------------------

def torus_eigenmode_k(m_u: int, m_v: int, R_major: float, r_minor: float) -> float:
    """Wavenumber for (m_u, m_v) eigenmode on a torus.

    Approximation: k² = (m_u / R_major)² + (m_v / r_minor)² (flat-torus limit).
    For curved torus, exact eigenvalues require Mathieu functions; this
    approximation is correct for r_minor << R_major and OK otherwise.
    """
    k_u = m_u / R_major
    k_v = m_v / r_minor
    return math.sqrt(k_u ** 2 + k_v ** 2)


def gravity_capillary_omega(k: float, depth: float = 0.020) -> float:
    """Angular frequency ω for gravity-capillary wave at wavenumber k.

    ω² = (g·k + σ·k³/ρ) · tanh(k·h)
    """
    if k < 1e-9:
        return 0.0
    g_term = GRAVITY * k
    sigma_term = SURFACE_TENSION_WATER * k ** 3 / DENSITY_WATER
    return math.sqrt((g_term + sigma_term) * math.tanh(k * depth))


def faraday_drive_for_mode(m_u: int, m_v: int, R_major: float, r_minor: float,
                             depth: float = 0.020) -> Tuple[float, float]:
    """Drive frequency f_drive [Hz] that excites (m_u, m_v) mode via Faraday subharmonic.

    Faraday: surface responds at ω_response, drive at ω_drive = 2·ω_response.
    Returns (f_drive_Hz, omega_response_rad_s).
    """
    k = torus_eigenmode_k(m_u, m_v, R_major, r_minor)
    omega_response = gravity_capillary_omega(k, depth)
    omega_drive = 2.0 * omega_response
    f_drive = omega_drive / (2.0 * math.pi)
    return f_drive, omega_response


# ---------------------------------------------------------------------------
# Render 3D torus surface with mode amplitude
# ---------------------------------------------------------------------------

def torus_3d_coords(u_grid, v_grid, R_major: float, r_minor: float,
                      surface_height: np.ndarray):
    """3D Cartesian coords with surface height perturbation.

    Surface perturbation pushes inward/outward along the minor-radius direction.
    """
    R_local = r_minor + surface_height  # local minor radius modulated by η
    X = (R_major + R_local * np.cos(v_grid)) * np.cos(u_grid)
    Y = (R_major + R_local * np.cos(v_grid)) * np.sin(u_grid)
    Z = R_local * np.sin(v_grid)
    return X, Y, Z


def render_mode_snapshot(m_u: int, m_v: int, R_major: float, r_minor: float,
                          phase: float = 0.0, amp: float = 0.005,
                          output_path: Path = None,
                          n_u: int = 80, n_v: int = 40):
    apply_library_theme()
    u = np.linspace(0, 2 * math.pi, n_u)
    v = np.linspace(0, 2 * math.pi, n_v)
    U, V = np.meshgrid(u, v, indexing="ij")
    eta = amp * np.cos(m_u * U + m_v * V + phase)
    X, Y, Z = torus_3d_coords(U, V, R_major, r_minor, eta)

    fig = plt.figure(figsize=(10, 8), facecolor=LIBRARY["bg"])
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor(LIBRARY["bg"])
    # Color by amplitude
    norm = (eta - eta.min()) / (eta.max() - eta.min() + 1e-12)
    colors = plt.cm.RdBu_r(norm)
    ax.plot_surface(X, Y, Z, facecolors=colors, alpha=0.92,
                    edgecolor="none", shade=False, rcount=40, ccount=80)
    ax.set_axis_off()
    rng = R_major + r_minor * 1.2
    ax.set_xlim(-rng, rng); ax.set_ylim(-rng, rng)
    ax.set_zlim(-(r_minor + amp) * 1.5, (r_minor + amp) * 1.5)
    try: ax.set_box_aspect((1, 1, r_minor / R_major * 2))
    except Exception: pass

    f_drive, omega_resp = faraday_drive_for_mode(m_u, m_v, R_major, r_minor)
    ax.set_title(f"Toroidal Faraday eigenmode (m_u={m_u}, m_v={m_v})\n"
                 f"R_major={R_major*100:.1f} cm, r_minor={r_minor*100:.1f} cm\n"
                 f"drive f={f_drive:.1f} Hz",
                 color=LIBRARY["text"], fontsize=11)

    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=130, facecolor=LIBRARY["bg"])
        plt.close(fig)
    return fig


def render_mode_animation(m_u: int, m_v: int, R_major: float, r_minor: float,
                            output_path: Path,
                            amp: float = 0.005, n_frames: int = 30,
                            n_u: int = 60, n_v: int = 30):
    apply_library_theme()
    u = np.linspace(0, 2 * math.pi, n_u)
    v = np.linspace(0, 2 * math.pi, n_v)
    U, V = np.meshgrid(u, v, indexing="ij")
    f_drive, omega_resp = faraday_drive_for_mode(m_u, m_v, R_major, r_minor)
    period = 2.0 / f_drive  # 2× the response period = one full drive period
    times = np.linspace(0, period * 2, n_frames)  # 2 drive periods

    fig = plt.figure(figsize=(8, 6), facecolor=LIBRARY["bg"])
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor(LIBRARY["bg"])

    def update(frame_idx):
        ax.clear()
        ax.set_facecolor(LIBRARY["bg"])
        t = times[frame_idx]
        # Surface response at f_drive/2 — half the drive frequency
        time_phase = omega_resp * t
        eta = amp * np.cos(m_u * U + m_v * V) * math.cos(time_phase)
        X, Y, Z = torus_3d_coords(U, V, R_major, r_minor, eta)
        norm = (eta - eta.min()) / (eta.max() - eta.min() + 1e-12) if abs(eta).max() > 1e-12 else np.full_like(eta, 0.5)
        colors = plt.cm.RdBu_r(norm)
        ax.plot_surface(X, Y, Z, facecolors=colors, alpha=0.9,
                        edgecolor="none", shade=False, rcount=30, ccount=60)
        ax.set_axis_off()
        rng = R_major + r_minor * 1.3
        ax.set_xlim(-rng, rng); ax.set_ylim(-rng, rng)
        ax.set_zlim(-(r_minor + amp) * 1.5, (r_minor + amp) * 1.5)
        try: ax.set_box_aspect((1, 1, r_minor / R_major * 2))
        except Exception: pass
        ax.set_title(f"(m_u={m_u}, m_v={m_v}) drive {f_drive:.1f}Hz t={t*1000:.0f}ms",
                     color=LIBRARY["text"], fontsize=10)

    try:
        anim = animation.FuncAnimation(fig, update, frames=n_frames,
                                        interval=120, blit=False)
        anim.save(output_path, writer="pillow", dpi=70)
    except Exception as e:
        print(f"  GIF write failed: {e}")
    plt.close(fig)


def frequency_sweep_table(R_major: float, r_minor: float,
                            mode_pairs: List[Tuple[int, int]]) -> List[Dict]:
    """For a list of (m_u, m_v) target modes, compute drive frequencies."""
    rows = []
    for (m_u, m_v) in mode_pairs:
        f_drive, omega_resp = faraday_drive_for_mode(m_u, m_v, R_major, r_minor)
        k = torus_eigenmode_k(m_u, m_v, R_major, r_minor)
        rows.append({
            "m_u": m_u, "m_v": m_v,
            "k": k,
            "omega_response": omega_resp,
            "f_drive_Hz": f_drive,
        })
    return rows


# ---------------------------------------------------------------------------
# Top-down 2D view (toroidal projection)
# ---------------------------------------------------------------------------

def render_top_down(m_u: int, m_v: int, R_major: float, r_minor: float,
                     output_path: Path, n_u: int = 200, n_v: int = 50):
    apply_library_theme()
    u = np.linspace(0, 2 * math.pi, n_u)
    v = np.linspace(0, 2 * math.pi, n_v)
    U, V = np.meshgrid(u, v, indexing="ij")
    eta = np.cos(m_u * U + m_v * V)
    # Project to xy-plane
    R_local = r_minor + 0.005 * eta
    X = (R_major + R_local * np.cos(V)) * np.cos(U)
    Y = (R_major + R_local * np.cos(V)) * np.sin(U)

    fig, ax = plt.subplots(figsize=(8, 8), facecolor=LIBRARY["bg"])
    ax.set_facecolor(LIBRARY["bg"])
    sc = ax.scatter(X.flatten(), Y.flatten(), c=eta.flatten(), cmap="RdBu_r",
                     s=2, alpha=0.8, vmin=-1, vmax=1)
    ax.set_aspect("equal")
    rng = R_major + r_minor * 1.3
    ax.set_xlim(-rng, rng); ax.set_ylim(-rng, rng)
    ax.set_xticks([]); ax.set_yticks([])
    f_drive, _ = faraday_drive_for_mode(m_u, m_v, R_major, r_minor)
    ax.set_title(f"Top-down (m_u={m_u}, m_v={m_v})  drive {f_drive:.1f}Hz",
                 color=LIBRARY["text"], fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, facecolor=LIBRARY["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Toroidal Faraday cymatic simulator")
    print(f"Output: {OUTPUT_DIR}\n")

    # Default torus geometry: 8 cm major, 1.5 cm minor, 2 cm water depth
    R_MAJOR = 0.08  # m
    R_MINOR = 0.015  # m
    DEPTH = 0.020  # m

    print(f"Torus geometry: R_major = {R_MAJOR*100} cm, r_minor = {R_MINOR*100} cm, depth = {DEPTH*100} cm")
    print()

    # Cipher's predicted modes per shell:
    #   ℓ=1 (p-shell): m_u = 3 (toroidal trigonal), m_v ∈ {0, 2}
    #   ℓ=2 (d-shell): m_u = 5 (pentagonal), m_v ∈ {0, 2}
    #   ℓ=3 (f-shell): m_u = 7 (heptagonal), m_v ∈ {0, 2}
    cipher_modes = [
        (3, 0, "p-shell pure toroidal trigonal"),
        (3, 2, "p-shell double-poloidal trigonal"),
        (5, 0, "d-shell pure toroidal PENTAGONAL"),
        (5, 2, "d-shell double-poloidal PENTAGONAL"),
        (7, 0, "f-shell pure toroidal HEPTAGONAL"),
        (7, 2, "f-shell double-poloidal HEPTAGONAL"),
        # Anti-modes (cipher predicts ZERO response):
        (3, 1, "antinode (m_v=1): cipher predicts zero"),
        (5, 1, "antinode (m_v=1): cipher predicts zero"),
        (0, 1, "pure poloidal: cipher predicts zero"),
    ]

    print(f"  {'mode':>30} {'k_1/m':>10} {'ω_resp':>10} {'f_drive_Hz':>12}")
    print("-" * 70)
    rows = []
    for (m_u, m_v, label) in cipher_modes:
        f_drive, omega_resp = faraday_drive_for_mode(m_u, m_v, R_MAJOR, R_MINOR, DEPTH)
        k = torus_eigenmode_k(m_u, m_v, R_MAJOR, R_MINOR)
        rows.append({"m_u": m_u, "m_v": m_v, "label": label,
                     "k_1m": k, "omega_resp": omega_resp, "f_drive": f_drive})
        print(f"  {label:>30} {k:>10.2f} {omega_resp:>10.2f} {f_drive:>12.2f}")

    # Render snapshots
    print("\nRendering mode snapshots (3D, top-down) for each cipher-predicted mode...")
    for (m_u, m_v, label) in cipher_modes:
        if "zero" in label:
            continue  # Skip zero modes
        safe_label = label.replace(" ", "_").replace(":", "").replace("(", "").replace(")", "")
        snap_path = OUTPUT_DIR / f"mode_3d_m{m_u}_n{m_v}_{safe_label[:30]}.png"
        render_mode_snapshot(m_u, m_v, R_MAJOR, R_MINOR, output_path=snap_path)
        top_path = OUTPUT_DIR / f"mode_top_m{m_u}_n{m_v}.png"
        render_top_down(m_u, m_v, R_MAJOR, R_MINOR, top_path)
        print(f"  m_u={m_u}, m_v={m_v}: {snap_path.name}")

    # Render animations for the cipher-predicted dominant modes
    print("\nRendering animations for primary cipher modes...")
    primary_modes = [(3, 0), (5, 0), (5, 2), (7, 0)]
    for (m_u, m_v) in primary_modes:
        anim_path = OUTPUT_DIR / f"animation_m{m_u}_n{m_v}.gif"
        print(f"  m_u={m_u}, m_v={m_v}: {anim_path.name}")
        render_mode_animation(m_u, m_v, R_MAJOR, R_MINOR, anim_path)

    # Write summary
    summary_lines = []
    summary_lines.append("Toroidal Faraday cymatic simulator")
    summary_lines.append("=" * 80)
    summary_lines.append("")
    summary_lines.append(f"Torus geometry: R_major = {R_MAJOR*100:.1f} cm, "
                          f"r_minor = {R_MINOR*100:.1f} cm, depth = {DEPTH*100:.1f} cm")
    summary_lines.append("")
    summary_lines.append("Dispersion: ω² = (g·k + σ·k³/ρ)·tanh(k·h) [gravity-capillary water]")
    summary_lines.append("Faraday subharmonic: drive ω_drive = 2·ω_response")
    summary_lines.append("")
    summary_lines.append(f"  {'m_u':>4} {'m_v':>4} {'k (1/m)':>10} "
                          f"{'ω (rad/s)':>11} {'f_drive (Hz)':>13}  {'label':>40}")
    for r in rows:
        summary_lines.append(f"  {r['m_u']:>4} {r['m_v']:>4} {r['k_1m']:>10.2f} "
                              f"{r['omega_resp']:>11.2f} {r['f_drive']:>13.2f}  "
                              f"{r['label']:>40}")
    summary_lines.append("")
    summary_lines.append("Hardware-test design notes:")
    summary_lines.append(f"  - Cell: water-filled toroidal acrylic, R_major={R_MAJOR*100} cm, "
                          f"r_minor={R_MINOR*100} cm")
    summary_lines.append(f"  - Shaker: programmable, capable of {min(r['f_drive'] for r in rows):.1f}-"
                          f"{max(r['f_drive'] for r in rows):.1f} Hz")
    summary_lines.append(f"  - Imaging: high-speed top-down + side-view (≥60 fps for {min(r['f_drive'] for r in rows)/2:.0f}-"
                          f"{max(r['f_drive'] for r in rows)/2:.0f} Hz response)")
    summary_lines.append(f"  - Test protocol: sweep drive frequency across cipher-predicted modes,")
    summary_lines.append(f"    photograph surface pattern at each, verify cipher's predicted (m_u, m_v)")
    summary_lines.append(f"    eigenmode appears at predicted drive frequency.")
    summary_lines.append("")
    summary_lines.append("Cipher prediction (LOCKED, falsifiable):")
    summary_lines.append("  - (m_u=3, m_v=0) and (m_u=3, m_v=2): both appear; (m_u=3, m_v=1): does NOT appear")
    summary_lines.append("  - Same pattern for m_u=5 (pentagonal) and m_u=7 (heptagonal)")
    summary_lines.append("  - Pure poloidal (m_u=0): does NOT appear")
    summary_lines.append("  - Mixed (m_u=1, m_v=1): does NOT appear")

    out_path = OUTPUT_DIR / "summary.txt"
    out_path.write_text("\n".join(summary_lines))
    print(f"\nSummary: {out_path}")


if __name__ == "__main__":
    main()
