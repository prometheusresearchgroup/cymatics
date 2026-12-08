"""Torus cymatic eigenmode test — extends pentagonal_cymatic_matchup to torus surface.

Per user 2026-05-20 direction: the disk Faraday test was clean; extend to a
true toroidal substrate matching the galactic-toroid framing.  Eigenmodes on a
flat torus (with periodic boundaries in toroidal angle u and poloidal angle v)
are:

  ψ_{m,n}(u, v) = exp(i·m·u + i·n·v)

with real form:

  φ_{m,n}(u, v) = cos(m·u + n·v)

Antinodes are at (u, v) where cos(m·u + n·v) = ±1.

Cipher prediction (from canonical_pts_toroidal): a set of vertex positions on
the torus surface with (u_i, v_i) coordinates.

Test: for each (m, n), score how well cipher vertices land at torus
eigenmode antinodes.

Output: analyses/torus_cymatic_eigenmode/
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from _v13_common import (  # noqa: E402
    LIBRARY,
    apply_library_theme,
    canonical_pts,
    canonical_pts_toroidal,
)

REPO_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = REPO_ROOT / "analyses" / "torus_cymatic_eigenmode"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

R_MAJOR = 1.0
R_MINOR = 0.35


def torus_to_3d(u, v, R=R_MAJOR, r=R_MINOR):
    return (
        (R + r * np.cos(v)) * np.cos(u),
        (R + r * np.cos(v)) * np.sin(u),
        r * np.sin(v),
    )


def cipher_torus_coordinates():
    """Get cipher's torus (u, v) coordinates for various shell sizes.

    canonical_pts_toroidal places electrons at:
      - u = 2πk/(2ℓ+1) for k=0..2ℓ
      - v = π/2 (top) or 3π/2 (bottom)
    """
    coords = {}
    for n in [6, 10, 14, 18]:
        pts_3d = canonical_pts_toroidal(n, R_major=R_MAJOR, r_minor=R_MINOR)
        # Extract (u, v) from 3D coords
        uv_list = []
        for p in pts_3d:
            x, y, z = p[0], p[1], p[2]
            u = math.atan2(y, x) % (2 * math.pi)
            # Solve for v from z = r·sin(v)
            sin_v = z / R_MINOR
            sin_v = max(-1.0, min(1.0, sin_v))
            # Determine sign of cos(v) from radial distance
            rxy = math.sqrt(x * x + y * y)
            cos_v = (rxy - R_MAJOR) / R_MINOR
            v = math.atan2(sin_v, cos_v) % (2 * math.pi)
            uv_list.append((u, v))
        coords[n] = uv_list
    return coords


def torus_eigenmode_field(m, n, n_u=200, n_v=100):
    """Compute cos(m·u + n·v) on a torus parameter grid."""
    u = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    v = np.linspace(0, 2 * np.pi, n_v, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")
    F = np.cos(m * U + n * V)
    return U, V, F


def score_cipher_on_torus_eigenmode(cipher_uv, m, n):
    """Mean |cos(m·u + n·v)|² at cipher vertices (max possible = 1)."""
    if len(cipher_uv) == 0:
        return float("nan")
    vals = [math.cos(m * u + n * v) ** 2 for (u, v) in cipher_uv]
    return float(np.mean(vals))


def render_torus_with_eigenmode(m, n_mode, cipher_n, output_path):
    apply_library_theme()
    U, V, F = torus_eigenmode_field(m, n_mode)
    # Sample at finer resolution for surface rendering
    u_grid = np.linspace(0, 2 * np.pi, 80)
    v_grid = np.linspace(0, 2 * np.pi, 40)
    Uf, Vf = np.meshgrid(u_grid, v_grid, indexing="ij")
    Ff = np.cos(m * Uf + n_mode * Vf)
    X, Y, Z = torus_to_3d(Uf, Vf)
    norm = (Ff - Ff.min()) / (Ff.max() - Ff.min() + 1e-12)
    colors = plt.cm.RdBu_r(norm)

    fig = plt.figure(figsize=(10, 8), facecolor=LIBRARY["bg"])
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor(LIBRARY["bg"])
    ax.plot_surface(X, Y, Z, facecolors=colors, alpha=0.85,
                    edgecolor="none", shade=False, rcount=40, ccount=80)

    # Overlay cipher vertices
    cipher_pts = canonical_pts_toroidal(cipher_n, R_major=R_MAJOR, r_minor=R_MINOR)
    if len(cipher_pts) > 0:
        ax.scatter(cipher_pts[:, 0] * 1.05, cipher_pts[:, 1] * 1.05,
                   cipher_pts[:, 2] * 1.05,
                   c=LIBRARY["gold"], s=120,
                   edgecolors=LIBRARY["text"], linewidths=0.7, zorder=10)

    ax.set_axis_off()
    rng = 1.5
    ax.set_xlim(-rng, rng); ax.set_ylim(-rng, rng); ax.set_zlim(-rng, rng)
    try: ax.set_box_aspect((1, 1, 1))
    except Exception: pass

    score = score_cipher_on_torus_eigenmode(
        cipher_torus_coordinates()[cipher_n], m, n_mode)
    ax.set_title(f"Torus eigenmode (m={m}, n={n_mode}) with cipher n={cipher_n}\n"
                 f"mean |cos(mu+nv)|² at vertices: {score:.4f}",
                 color=LIBRARY["text"], fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, facecolor=LIBRARY["bg"])
    plt.close(fig)
    return score


def main():
    print("Torus cymatic eigenmode test")
    print(f"Output: {OUTPUT_DIR}\n")

    # Get cipher torus coordinates for all relevant shells
    cipher_coords = cipher_torus_coordinates()
    print("Cipher torus coordinates (u, v):")
    for n, uv in cipher_coords.items():
        print(f"  n={n}: {len(uv)} pts")
        for (u, v) in uv:
            print(f"    u={math.degrees(u):6.1f}°  v={math.degrees(v):6.1f}°")

    # For each shell, test the cipher prediction against eigenmodes that
    # match the cipher's (2ℓ+1) toroidal symmetry.  Specifically, test:
    #   - (m=2ℓ+1, n=0): pure toroidal mode (azimuthal m-fold around the major axis)
    #   - (m=0, n=1): pure poloidal mode (alternates top/bottom along tube)
    #   - (m=2ℓ+1, n=1): mixed
    #   - (m=2ℓ+1, n=2): mixed (poloidal mode 2)
    print("\nScoring cipher on torus eigenmodes (mean |cos|² at vertices):")
    print(f"  {'shell':>6} {'2ℓ+1':>5} {'mode (m,n)':>12} {'score':>8}")
    print("-" * 40)

    score_table = []
    for ell, n_shell in [(1, 6), (2, 10), (3, 14)]:
        m_natural = 2 * ell + 1
        uv = cipher_coords[n_shell]
        for (m, nm) in [(m_natural, 0), (0, 1), (m_natural, 1), (m_natural, 2),
                        (m_natural, -1), (1, 1)]:
            score = score_cipher_on_torus_eigenmode(uv, m, nm)
            print(f"  {n_shell:>6} {m_natural:>5} {f'({m},{nm})':>12} {score:>8.4f}")
            score_table.append((ell, n_shell, m_natural, m, nm, score))

    # Render key matches
    print("\nRendering torus eigenmodes with cipher overlays...")
    rendered_modes = [
        (3, 0, 6, "l1_toroidal_m3"),
        (3, 1, 6, "l1_mixed_m3_n1"),
        (5, 0, 10, "l2_toroidal_m5"),
        (5, 1, 10, "l2_mixed_m5_n1"),
        (5, 2, 10, "l2_mixed_m5_n2"),
        (7, 0, 14, "l3_toroidal_m7"),
        (7, 1, 14, "l3_mixed_m7_n1"),
        (0, 1, 6, "l1_pure_poloidal"),
    ]
    for m, nm, cipher_n, label in rendered_modes:
        path = OUTPUT_DIR / f"torus_eigenmode_{label}.png"
        render_torus_with_eigenmode(m, nm, cipher_n, path)
        print(f"  {label}: {path.name}")

    # Write summary
    lines = []
    lines.append("Torus cymatic eigenmode test")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Test: cipher_pts_toroidal vertices vs flat-torus eigenmodes cos(m·u + n·v).")
    lines.append("Score = mean |cos|² at vertices (max = 1).")
    lines.append("")
    lines.append(f"{'ell':>4} {'n':>4} {'m_natural':>10} {'(m,n)':>10} {'score':>8}")
    lines.append("-" * 50)
    for (ell, n_shell, m_natural, m, nm, score) in score_table:
        lines.append(f"{ell:>4} {n_shell:>4} {m_natural:>10} "
                     f"({m},{nm}):>10 {score:>8.4f}")

    lines.append("")
    lines.append("Interpretation:")
    lines.append("  * (m_natural, 0) = pure toroidal mode with m-fold azimuthal")
    lines.append("    cipher predicts (2ℓ+1) toroidal positions; should score ~1.0")
    lines.append("    if cipher matches torus toroidal eigenmode antinodes.")
    lines.append("  * (m_natural, 1) = mixed mode (one poloidal node)")
    lines.append("    cipher has 2 poloidal positions; (m, 1) has 1 node along tube.")
    lines.append("    Could be high or low score depending on alignment.")
    lines.append("  * (0, 1) = pure poloidal mode")
    lines.append("    cipher has 2 poloidal positions at v=π/2 and v=3π/2.")
    lines.append("    cos(v) at these = 0 (both at v near ±π/2), so score should be ~0.")

    out_path = OUTPUT_DIR / "torus_eigenmode_summary.txt"
    out_path.write_text("\n".join(lines))
    print(f"\nSummary written: {out_path}")


if __name__ == "__main__":
    main()
