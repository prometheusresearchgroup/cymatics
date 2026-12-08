"""Pentagonal-frustration cymatic matchup forensic.

Per user 2026-05-20: cipher's pentagonal d-shell antiprism is the substrate-
honest reading of 3D pentagonal frustration.  Test: does pentagonal symmetry
show up in cymatic (Faraday/Chladni) standing waves?

If yes, that's empirical traction for cipher reading the substrate's natural
symmetry.  If no, the pentagonal might be a non-cymatic feature (still
substrate-honest, but read differently).

Method:
  For ℓ ∈ {2, 3} (d-shell, f-shell):
    Render cipher's canonical_pts on a sphere alongside the corresponding
    Faraday Bessel mode J_m(kr)·cos(mθ) on a disk with m = (2ℓ+1).
    Visually and quantitatively compare azimuthal antinode positions.

Output: analyses/pentagonal_cymatic_matchup/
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
OUTPUT_DIR = REPO_ROOT / "analyses" / "pentagonal_cymatic_matchup"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def faraday_disk_field(m: int, n: int, R: float = 1.0, grid_size: int = 250):
    """Generate Faraday subharmonic field η(r, θ) = J_m(k_{m,n}·r) · cos(m·θ)."""
    zeros = jn_zeros(m, n)
    k = zeros[n - 1] / R
    x = np.linspace(-R, R, grid_size)
    y = np.linspace(-R, R, grid_size)
    X, Y = np.meshgrid(x, y)
    Rmat = np.sqrt(X ** 2 + Y ** 2)
    Theta = np.arctan2(Y, X)
    W = jn(m, k * Rmat) * np.cos(m * Theta)
    W = np.where(Rmat <= R, W, np.nan)
    return X, Y, W


def find_disk_antinodes(X, Y, W):
    """Find approximate (x, y) positions of local maxima of |W|."""
    abs_W = np.abs(W)
    max_val = np.nanmax(abs_W)
    if max_val < 1e-12:
        return np.empty((0, 2))
    threshold = 0.5 * max_val
    peaks = []
    rows, cols = abs_W.shape
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            v = abs_W[i, j]
            if np.isnan(v) or v < threshold:
                continue
            neighborhood = abs_W[i-1:i+2, j-1:j+2]
            if v >= np.nanmax(neighborhood):
                peaks.append((X[i, j], Y[i, j]))
    # Dedupe within 0.05 unit
    deduped = []
    for p in peaks:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 0.05 ** 2 for q in deduped):
            deduped.append(p)
    return np.array(deduped) if deduped else np.empty((0, 2))


def project_to_xy_plane(pts_3d):
    """For cipher's d-shell antiprism, project to xy-plane to compare with disk Faraday."""
    return pts_3d[:, :2]


def render_matchup(ell: int, output_path: Path):
    apply_library_theme()
    n_shell = 2 * (2 * ell + 1)
    m_azimuthal = 2 * ell + 1  # cipher predicts (2ℓ+1)-fold pentagonal/heptagonal

    cipher_pts = canonical_pts(n_shell, r=1.0)
    cipher_xy = project_to_xy_plane(cipher_pts)
    # Filter to top hemisphere (z>0) to get one ring
    z_vals = cipher_pts[:, 2]
    top_mask = z_vals > 0.1
    cipher_top = cipher_xy[top_mask]

    # Faraday mode with matching m
    X, Y, W = faraday_disk_field(m_azimuthal, 1, R=1.0)
    antinodes = find_disk_antinodes(X, Y, W)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), facecolor=LIBRARY["bg"])

    # Left: cipher d-shell or f-shell on disk (top ring projected)
    ax = axes[0]
    ax.set_facecolor(LIBRARY["bg"])
    circle_theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(circle_theta), np.sin(circle_theta),
            color=LIBRARY["text"], linewidth=0.7, alpha=0.5)
    # All cipher vertices (faint)
    ax.scatter(cipher_xy[:, 0], cipher_xy[:, 1], c=LIBRARY["gold"],
               s=70, alpha=0.4, edgecolors=LIBRARY["text"], linewidths=0.5,
               label="cipher (all)")
    # Top ring (bright)
    ax.scatter(cipher_top[:, 0], cipher_top[:, 1], c=LIBRARY["gold"],
               s=150, edgecolors=LIBRARY["text"], linewidths=1.0,
               label=f"cipher top ring ({len(cipher_top)} pts)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.set_xticks([]); ax.set_yticks([])
    name = {2: "d-shell (pentagonal)", 3: "f-shell (heptagonal)"}.get(ell, f"ℓ={ell}")
    ax.set_title(f"Cipher {name}\n"
                 f"projected to xy-plane (top ring highlighted)",
                 color=LIBRARY["text"], fontsize=11)
    ax.legend(facecolor=LIBRARY["bg"], edgecolor=LIBRARY["border"],
              labelcolor=LIBRARY["text"], loc="upper right", fontsize=9)

    # Right: Faraday disk with matching m
    ax = axes[1]
    ax.set_facecolor(LIBRARY["bg"])
    max_amp = np.nanmax(np.abs(W))
    ax.imshow(W / max_amp, extent=(-1, 1, -1, 1), cmap="RdBu_r",
              origin="lower", aspect="equal", vmin=-1, vmax=1)
    ax.contour(X, Y, W, levels=[0], colors=[LIBRARY["text"]],
               linewidths=0.5, alpha=0.6)
    ax.plot(np.cos(circle_theta), np.sin(circle_theta),
            color=LIBRARY["text"], linewidth=0.7, alpha=0.5)
    if len(antinodes) > 0:
        ax.scatter(antinodes[:, 0], antinodes[:, 1], c=LIBRARY["accent"],
                   s=80, marker="o", edgecolors=LIBRARY["text"],
                   linewidths=0.7,
                   label=f"Faraday antinodes ({len(antinodes)})")
        ax.legend(facecolor=LIBRARY["bg"], edgecolor=LIBRARY["border"],
                  labelcolor=LIBRARY["text"], loc="upper right", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.set_title(f"Faraday Bessel mode J_{m_azimuthal}·cos({m_azimuthal}θ)\n"
                 f"{m_azimuthal}-fold azimuthal symmetry on disk",
                 color=LIBRARY["text"], fontsize=11)

    # Compute angular positions of both for comparison
    def to_angles(pts):
        return np.array([math.atan2(p[1], p[0]) % (2 * math.pi) for p in pts])

    cipher_angles = sorted(to_angles(cipher_top)) if len(cipher_top) else []
    antinode_angles = sorted(to_angles(antinodes)) if len(antinodes) else []
    # Take only the outermost ring of antinodes for fair comparison
    if len(antinodes) > 0:
        radii_anti = np.linalg.norm(antinodes, axis=1)
        # Take the outermost antinodes (within 10% of max radius)
        rmax = radii_anti.max()
        outer_mask = radii_anti > 0.9 * rmax
        outer_antinodes = antinodes[outer_mask]
        outer_angles = sorted(to_angles(outer_antinodes))
    else:
        outer_angles = []

    fig.suptitle(f"Pentagonal/heptagonal cymatic matchup — ℓ={ell}, m_azimuthal={m_azimuthal}\n"
                 f"cipher top ring: {len(cipher_top)} pts  ·  "
                 f"Faraday outer antinodes: {len(outer_angles)} pts",
                 color=LIBRARY["text"], fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, facecolor=LIBRARY["bg"])
    plt.close(fig)
    return {
        "ell": ell,
        "m_azimuthal": m_azimuthal,
        "n_cipher_top": len(cipher_top),
        "n_faraday_outer": len(outer_angles),
        "cipher_angles": [math.degrees(a) for a in cipher_angles],
        "faraday_outer_angles": [math.degrees(a) for a in outer_angles],
    }


def main():
    print("Pentagonal/heptagonal cymatic matchup forensic")
    print(f"Output: {OUTPUT_DIR}\n")

    summary_lines = []
    summary_lines.append("Pentagonal/heptagonal cymatic matchup")
    summary_lines.append("=" * 72)
    summary_lines.append("")
    summary_lines.append("Question: does cipher's (2ℓ+1)-fold ring match the Faraday Bessel")
    summary_lines.append("mode's m=(2ℓ+1) azimuthal antinode pattern?")
    summary_lines.append("")

    for ell in [2, 3]:
        path = OUTPUT_DIR / f"matchup_l{ell}.png"
        result = render_matchup(ell, path)
        print(f"ℓ={ell} (m_azim={result['m_azimuthal']}):")
        print(f"  cipher top ring: {result['n_cipher_top']} pts at angles "
              f"{[round(a, 1) for a in result['cipher_angles']]}°")
        print(f"  Faraday outer antinodes: {result['n_faraday_outer']} pts at "
              f"{[round(a, 1) for a in result['faraday_outer_angles']]}°")
        summary_lines.append(f"ℓ={ell}, m_azimuthal={result['m_azimuthal']}")
        summary_lines.append(f"  Cipher top ring ({result['n_cipher_top']} pts): "
                             f"{[round(a, 1) for a in result['cipher_angles']]}°")
        summary_lines.append(f"  Faraday outer antinodes "
                             f"({result['n_faraday_outer']} pts): "
                             f"{[round(a, 1) for a in result['faraday_outer_angles']]}°")
        summary_lines.append("")

    summary_lines.append("Interpretation:")
    summary_lines.append("  If cipher top-ring angles align with Faraday outer-antinode angles")
    summary_lines.append("  (within ~5°), then cipher's pentagonal/heptagonal substrate")
    summary_lines.append("  symmetry shows up in cymatic standing waves — empirical traction")
    summary_lines.append("  for substrate-honest reading.")
    summary_lines.append("  ")
    summary_lines.append("  Note: cipher places its top ring at azimuth 2πk/N + 0, Faraday")
    summary_lines.append("  J_m·cos(mθ) has antinodes at θ = 2πk/m (also evenly spaced).")
    summary_lines.append("  So they should MATCH BY CONSTRUCTION when n_cipher = m_azimuthal.")
    summary_lines.append("  The test is then a sanity check that the cipher's substrate")
    summary_lines.append("  symmetry IS the natural cymatic m-fold symmetry.")

    out_path = OUTPUT_DIR / "matchup_summary.txt"
    out_path.write_text("\n".join(summary_lines))
    print(f"\nSummary written: {out_path}")


if __name__ == "__main__":
    main()
