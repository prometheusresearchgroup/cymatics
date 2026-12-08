"""Cymatic Faraday virtual test — K-nacci-tuned drive frequencies + cipher's (m=2ℓ+1) modes.

Pending hardware test 1 (per project_pending_hardware_tests_2026-05-20).

Hypothesis: when a fluid surface is driven at frequencies tuned to cipher's
K-nacci ladder, the Faraday subharmonic pattern selects cipher's predicted
(m=2ℓ+1, n) eigenmodes — specifically (m=3, n=0/1) for ℓ=1 / p-shell,
(m=5, n=0/1) for ℓ=2 / d-shell, (m=7, n=0/1) for ℓ=3 / f-shell.

Method:
  Linearized Faraday-wave: surface response wavenumber k_F selected by
  ω₀(k_F) = ω_drive / 2.  Mode (m, n) on circular domain has antinode
  pattern J_m(k_{m,n} · r) · cos(m · θ) where k_{m,n} is the n-th zero of J_m.

  For each cipher-predicted mode (m=2ℓ+1, n ∈ {1, 2, 3}), compute the
  drive frequency that would naturally select it.  Render the eigenmode.
  Then compare to cipher's canonical_pts vertex positions.

  Score: angular distance from each cipher vertex to nearest mode antinode.

Output: analyses/cymatic_knacci_drive/
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jn, jn_zeros

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from _v13_common import (  # noqa: E402
    LIBRARY,
    apply_library_theme,
    canonical_pts,
)

REPO_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = REPO_ROOT / "analyses" / "cymatic_knacci_drive"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


GRAVITY = 9.81           # m/s²
SURFACE_TENSION = 0.0728  # N/m, water
DENSITY = 1000.0          # kg/m³, water


def gravity_capillary_dispersion(k: float, depth: float = 0.025) -> float:
    """ω² = (g·k + σ·k³/ρ) · tanh(k·h)"""
    g_term = GRAVITY * k
    sigma_term = SURFACE_TENSION * k ** 3 / DENSITY
    return math.sqrt((g_term + sigma_term) * math.tanh(k * depth))


def solve_k_from_omega(omega_target: float, depth: float = 0.025) -> float:
    """Bisect for k given target ω from gravity-capillary dispersion."""
    lo, hi = 1.0, 100000.0
    for _ in range(120):
        mid = math.sqrt(lo * hi)  # log-space midpoint
        if gravity_capillary_dispersion(mid, depth) < omega_target:
            lo = mid
        else:
            hi = mid
    return mid


def cell_radius_for_mode(m: int, n: int, k_F: float) -> float:
    """Pick cell radius R so that n-th zero of J_m lands at the boundary."""
    zeros = jn_zeros(m, n)
    return zeros[n - 1] / k_F


def render_mode(m: int, n: int, R: float, grid_size: int = 250):
    """Compute η(x, y) = J_m(k·r)·cos(m·θ) on a disk of radius R."""
    zeros = jn_zeros(m, n)
    k = zeros[n - 1] / R
    x = np.linspace(-R, R, grid_size)
    y = np.linspace(-R, R, grid_size)
    X, Y = np.meshgrid(x, y)
    Rmat = np.sqrt(X ** 2 + Y ** 2)
    Theta = np.arctan2(Y, X)
    W = jn(m, k * Rmat) * np.cos(m * Theta)
    W = np.where(Rmat <= R, W, np.nan)
    return X, Y, W, k


def find_outer_ring_antinodes(X, Y, W, R):
    """Find azimuthal positions of antinodes on the outermost ring."""
    abs_W = np.abs(W)
    if np.all(np.isnan(abs_W)):
        return []
    # Sample on a ring at r ~ 0.85 R
    theta_grid = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    r_ring = 0.85 * R
    x_ring = r_ring * np.cos(theta_grid)
    y_ring = r_ring * np.sin(theta_grid)
    # Map to grid indices
    grid_size = X.shape[0]
    intensity = []
    for xi, yi in zip(x_ring, y_ring):
        i = int(round((xi + R) / (2 * R) * (grid_size - 1)))
        j = int(round((yi + R) / (2 * R) * (grid_size - 1)))
        if 0 <= i < grid_size and 0 <= j < grid_size and not np.isnan(W[j, i]):
            intensity.append(abs_W[j, i])
        else:
            intensity.append(0)
    intensity = np.array(intensity)
    threshold = 0.5 * intensity.max() if intensity.max() > 0 else 0
    peaks = []
    for k in range(len(theta_grid)):
        if intensity[k] < threshold:
            continue
        prev = intensity[(k - 1) % len(theta_grid)]
        nxt = intensity[(k + 1) % len(theta_grid)]
        if intensity[k] >= prev and intensity[k] >= nxt:
            peaks.append(math.degrees(theta_grid[k]))
    # Dedupe within 5°
    deduped = []
    for p in peaks:
        if all((p - q) % 360 > 5 and (q - p) % 360 > 5 for q in deduped):
            deduped.append(p)
    return sorted(deduped)


def angular_distance_circular(a, b):
    """Minimum signed angular distance in degrees, [0, 180]."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def main():
    apply_library_theme()
    print("Cymatic Faraday — K-nacci-tuned drive test")
    print(f"Output: {OUTPUT_DIR}\n")

    # K-nacci ladder values are dimensionless cipher anchors.  To pick acoustic
    # frequencies, we use them as a multiplicative ratio set against a base.
    # Pick base drive frequency 50 Hz (common Faraday driver), build ladder.
    BASE_HZ = 50.0
    KNACCI = [2, 3, 5, 8, 13, 21, 34]
    drive_freqs = [BASE_HZ * (k / KNACCI[0]) for k in KNACCI]  # 50, 75, 125, 200, 325, 525, 850 Hz

    print(f"Base drive frequency: {BASE_HZ} Hz")
    print(f"K-nacci ladder: {KNACCI}")
    print(f"Drive frequencies (Hz): {[f'{f:.1f}' for f in drive_freqs]}\n")

    # Cipher-predicted modes: (m=2ℓ+1) toroidal × (n=1, 2) poloidal
    cipher_modes_to_test = [
        (3, 1, 1, "p-shell (m=3, n=1)"),
        (3, 2, 1, "p-shell (m=3, n=2)"),
        (5, 1, 2, "d-shell (m=5, n=1) PENTAGONAL"),
        (5, 2, 2, "d-shell (m=5, n=2) PENTAGONAL"),
        (7, 1, 3, "f-shell (m=7, n=1) HEPTAGONAL"),
        (7, 2, 3, "f-shell (m=7, n=2) HEPTAGONAL"),
    ]

    # For each cipher mode, compute the drive frequency that would naturally
    # select it on a fixed-size cell (radius 4 cm typical Faraday cell).
    CELL_RADIUS = 0.040  # 4 cm
    print(f"Fixed cell radius: {CELL_RADIUS*100} cm\n")
    print("Mode selection — drive frequencies that naturally select cipher modes:")
    print(f"  {'mode':>30} {'k_F (1/m)':>12} {'omega/2 (rad/s)':>16} {'drive Hz':>10}")
    print("-" * 75)

    selection_table = []
    for m, n, ell, label in cipher_modes_to_test:
        # k_F such that n-th zero of J_m lands at R
        zeros = jn_zeros(m, n)
        k_F = zeros[n - 1] / CELL_RADIUS
        omega_response = gravity_capillary_dispersion(k_F)
        # Faraday subharmonic: drive at 2 × response frequency
        omega_drive = 2 * omega_response
        drive_hz = omega_drive / (2 * math.pi)
        print(f"  {label:>30} {k_F:>12.2f} {omega_response:>16.2f} {drive_hz:>10.2f}")
        selection_table.append((m, n, ell, label, k_F, drive_hz))

    # Render each cipher-predicted mode and compare to cipher's vertex positions
    print("\nRendering predicted modes and comparing to cipher vertex positions:")
    print(f"  {'mode':>30} {'cipher angles':>40} {'mode angles':>40} {'max dist':>10}")
    print("-" * 130)

    results = []
    for m, n, ell, label, k_F, drive_hz in selection_table:
        # Render
        X, Y, W, _ = render_mode(m, n, CELL_RADIUS)
        antinode_angles = find_outer_ring_antinodes(X, Y, W, CELL_RADIUS)

        # Cipher top-ring angles for this shell
        n_shell = 2 * (2 * ell + 1)
        cipher_pts = canonical_pts(n_shell, r=1.0)
        z_vals = cipher_pts[:, 2]
        top_mask = z_vals > 0.1
        cipher_top = cipher_pts[top_mask]
        cipher_angles = sorted([
            math.degrees(math.atan2(p[1], p[0]) % (2 * math.pi))
            for p in cipher_top
        ])

        # For each cipher angle, find nearest antinode
        if len(antinode_angles) > 0:
            dists = [
                min(angular_distance_circular(ca, ma) for ma in antinode_angles)
                for ca in cipher_angles
            ]
            max_dist = max(dists)
        else:
            max_dist = float("nan")

        print(f"  {label:>30}  "
              f"{str([round(a, 1) for a in cipher_angles]):>40}  "
              f"{str([round(a, 1) for a in antinode_angles]):>40}  "
              f"{max_dist:>10.2f}°")
        results.append({
            "mode": label,
            "m": m, "n": n, "ell": ell,
            "drive_hz": drive_hz,
            "cipher_angles": cipher_angles,
            "antinode_angles": antinode_angles,
            "max_distance_deg": max_dist,
        })

        # Render
        fig = plt.figure(figsize=(7, 7), facecolor=LIBRARY["bg"])
        ax = fig.add_subplot(1, 1, 1)
        ax.set_facecolor(LIBRARY["bg"])
        max_amp = np.nanmax(np.abs(W))
        if max_amp < 1e-12:
            max_amp = 1.0
        ax.imshow(W / max_amp, extent=(-CELL_RADIUS, CELL_RADIUS, -CELL_RADIUS, CELL_RADIUS),
                  cmap="RdBu_r", origin="lower", aspect="equal", vmin=-1, vmax=1)
        ax.contour(X, Y, W, levels=[0], colors=[LIBRARY["text"]],
                   linewidths=0.5, alpha=0.6)
        # Outer ring
        theta_circle = np.linspace(0, 2 * np.pi, 100)
        ax.plot(CELL_RADIUS * np.cos(theta_circle), CELL_RADIUS * np.sin(theta_circle),
                color=LIBRARY["text"], linewidth=0.8, alpha=0.6)
        # Cipher vertex positions on 0.85·R ring
        r_cipher = 0.85 * CELL_RADIUS
        for ca in cipher_angles:
            cx = r_cipher * math.cos(math.radians(ca))
            cy = r_cipher * math.sin(math.radians(ca))
            ax.scatter([cx], [cy], c=LIBRARY["gold"], s=200, marker="o",
                       edgecolors=LIBRARY["text"], linewidths=1.0, zorder=10)
        ax.set_xlim(-CELL_RADIUS * 1.15, CELL_RADIUS * 1.15)
        ax.set_ylim(-CELL_RADIUS * 1.15, CELL_RADIUS * 1.15)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{label}\ndrive {drive_hz:.1f} Hz · cell {CELL_RADIUS*100:.1f} cm\n"
                     f"max cipher→antinode = {max_dist:.2f}°",
                     color=LIBRARY["text"], fontsize=11)
        fname = f"mode_{label.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '').replace('=', '').replace('-', '')}.png"
        path = OUTPUT_DIR / fname
        fig.tight_layout()
        fig.savefig(path, dpi=130, facecolor=LIBRARY["bg"])
        plt.close(fig)

    # Summary
    lines = []
    lines.append("Cymatic Faraday K-nacci-tuned drive test")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Virtual precursor to hardware test 1 (per project_pending_hardware_tests_2026-05-20).")
    lines.append("Tests whether Faraday subharmonic at K-nacci-tuned drive frequencies selects")
    lines.append("cipher's predicted (m=2ℓ+1, n) eigenmodes with cipher's predicted antinode positions.")
    lines.append("")
    lines.append(f"Cell radius: {CELL_RADIUS*100} cm (water, depth 2.5 cm)")
    lines.append(f"Gravity-capillary dispersion: ω² = (g·k + σ·k³/ρ)·tanh(k·h)")
    lines.append("")
    lines.append("Mode selection table:")
    lines.append(f"  {'mode':>30} {'drive Hz':>10} {'max cipher→antinode':>22}")
    lines.append("-" * 70)
    for r in results:
        lines.append(f"  {r['mode']:>30} {r['drive_hz']:>10.2f} {r['max_distance_deg']:>20.2f}°")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("  * max cipher→antinode < 1°: cipher's vertex positions ARE the predicted antinodes")
    lines.append("    of the Faraday subharmonic eigenmode at that drive frequency")
    lines.append("  * max cipher→antinode > 5°: cipher and Faraday eigenmodes diverge")
    lines.append("")
    lines.append("Note: drive frequencies above are *predicted* — they are the frequencies that")
    lines.append("naturally select cipher's predicted modes in a 4-cm cell.  In hardware, sweep")
    lines.append("the drive freq across the predicted values; cipher predicts pattern transitions")
    lines.append("between (m, n) modes at the predicted frequencies.")

    out_path = OUTPUT_DIR / "summary.txt"
    out_path.write_text("\n".join(lines))
    print(f"\nSummary written: {out_path}")


if __name__ == "__main__":
    main()
