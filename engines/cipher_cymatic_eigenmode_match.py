"""Cipher cymatic eigenmode-match test (2026-05-20).

Question: which rendering — bicone or torus — better predicts where wave
energy concentrates on the cipher's substrate?

Test design:
  For each ℓ ∈ {1, 2, 3, 4}:
    For each m ∈ {0, ℓ} (zonal & maximally-azimuthal):
      Generate the real spherical harmonic field Re(Y_ℓ^m) on the sphere.
      Compute |Re(Y_ℓ^m)|² (the wave-energy density at angular position).
      Sample at:
        - Bicone vertex positions (canonical_pts(2(2ℓ+1)))
        - Toroidal band positions (canonical_pts_toroidal(2(2ℓ+1)) projected to sphere)
      Compute mean |Re(Y)|² for each set (normalized to field max).
      Higher score = better alignment with where the wave concentrates.

The data decides which rendering reads the cymatic substrate more faithfully.

Per [[c-potential-bandwidth-vs-metric]] dual-rendering discipline: this test
is NOT to declare one rendering "correct."  It is to map which (ℓ, m) regimes
each rendering reads better — both will likely win on some modes.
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
from scipy.special import sph_harm_y as _sph_harm_y

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from _v13_common import (  # noqa: E402
    LIBRARY,
    apply_library_theme,
    canonical_pts,
    canonical_pts_toroidal,
    canonical_pts_spindle,
)

REPO_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = REPO_ROOT / "analyses" / "cipher_cymatic_eigenmode_match"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sph_harm(m, ell, phi, theta):
    return _sph_harm_y(ell, m, theta, phi)


def real_sph_harm(ell, m, theta, phi):
    Y = sph_harm(abs(m), ell, phi, theta)
    if m > 0:
        return math.sqrt(2.0) * np.real(Y)
    if m < 0:
        return math.sqrt(2.0) * np.imag(Y)
    return np.real(Y)


def cart_to_sphere(pts):
    """Convert Cartesian (x,y,z) to (theta, phi) on unit sphere."""
    radii = np.linalg.norm(pts, axis=1)
    radii_safe = np.where(radii < 1e-9, 1e-9, radii)
    theta = np.arccos(np.clip(pts[:, 2] / radii_safe, -1.0, 1.0))
    phi = np.arctan2(pts[:, 1], pts[:, 0])
    return theta, phi


def project_to_sphere(pts):
    """Radial projection onto unit sphere.  Handles origin (degenerate to no-op)."""
    radii = np.linalg.norm(pts, axis=1, keepdims=True)
    radii = np.where(radii < 1e-9, 1.0, radii)  # keep origin at origin
    return pts / radii


def score_rendering(pts_3d, ell, m):
    """Sample |Re(Y_ℓ^m)|² at each prediction point (projected to sphere).

    Returns (mean_score_normalized_to_field_max, individual_scores).
    Origin points (norm 0) are skipped from scoring (they're the n=1 pathology).
    """
    if len(pts_3d) == 0:
        return float("nan"), np.array([])
    radii = np.linalg.norm(pts_3d, axis=1)
    nonzero_mask = radii > 1e-9
    if nonzero_mask.sum() == 0:
        return 0.0, np.zeros(len(pts_3d))  # all-at-origin: zero score (worst)
    sphere_pts = project_to_sphere(pts_3d[nonzero_mask])
    theta, phi = cart_to_sphere(sphere_pts)
    Y_vals = real_sph_harm(ell, m, theta, phi)
    intensity = Y_vals ** 2

    # Compute field max over a dense sphere sample for normalization
    n_t, n_p = 100, 200
    th_grid = np.linspace(1e-4, np.pi - 1e-4, n_t)
    ph_grid = np.linspace(0, 2 * np.pi, n_p, endpoint=False)
    TG, PG = np.meshgrid(th_grid, ph_grid, indexing="ij")
    Y_grid = real_sph_harm(ell, m, TG, PG)
    field_max = float(np.max(Y_grid ** 2))
    if field_max < 1e-12:
        field_max = 1.0

    normed = intensity / field_max
    full_scores = np.zeros(len(pts_3d))
    full_scores[nonzero_mask] = normed
    # Origin points contribute 0 to score (penalize n=1 bicone)
    return float(np.mean(full_scores)), full_scores


def render_comparison_panel(ell, m, output_path):
    """Render sphere with |Re(Y_ℓ^m)|² field plus three prediction overlays.

    Three side-by-side 3D subplots: bicone | torus | spindle.
    """
    apply_library_theme()
    n = 2 * (2 * ell + 1)  # full shell capacity

    # Sample the harmonic field on a sphere
    n_t, n_p = 90, 180
    theta = np.linspace(1e-4, np.pi - 1e-4, n_t)
    phi = np.linspace(0, 2 * np.pi, n_p, endpoint=False)
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    X = np.sin(TH) * np.cos(PH)
    Y = np.sin(TH) * np.sin(PH)
    Z = np.cos(TH)
    Yf = real_sph_harm(ell, m, TH, PH)
    intensity = Yf ** 2
    norm = intensity / max(intensity.max(), 1e-12)
    colors = plt.cm.inferno(norm)

    # Predictions
    bicone_pts = canonical_pts(n, r=1.0)
    torus_pts = canonical_pts_toroidal(n, R_major=1.0, r_minor=0.35)
    spindle_pts = canonical_pts_spindle(n, R_outer=1.0, alpha_deg=60.0)

    bicone_score, _ = score_rendering(bicone_pts, ell, m)
    torus_score, _ = score_rendering(torus_pts, ell, m)
    spindle_score, _ = score_rendering(spindle_pts, ell, m)

    fig = plt.figure(figsize=(15, 5.5), facecolor=LIBRARY["bg"])

    def draw_panel(ax, pts_3d, title_prefix, score):
        ax.set_facecolor(LIBRARY["bg"])
        ax.plot_surface(X, Y, Z, facecolors=colors, alpha=0.85,
                        edgecolor="none", shade=False, rcount=40, ccount=80)
        on_sphere = project_to_sphere(pts_3d)
        radii = np.linalg.norm(pts_3d, axis=1)
        # Highlight origin-coincident points (collapse pathology) in red
        for k, (p, rk) in enumerate(zip(on_sphere, radii)):
            if rk < 1e-9:
                ax.scatter([0], [0], [0], c=LIBRARY["accent"], s=180,
                           marker="x", linewidths=2.5, zorder=11)
            else:
                ax.scatter([p[0] * 1.12], [p[1] * 1.12], [p[2] * 1.12],
                           c=LIBRARY["gold"], s=100,
                           edgecolors=LIBRARY["text"], linewidths=0.6, zorder=10)
        ax.set_axis_off()
        rng = 1.4
        ax.set_xlim(-rng, rng); ax.set_ylim(-rng, rng); ax.set_zlim(-rng, rng)
        try: ax.set_box_aspect((1, 1, 1))
        except Exception: pass
        ax.set_title(f"{title_prefix} (n={n}) on |Y_{ell}^{m}|²\n"
                     f"mean wave-energy: {score:.3f}",
                     color=LIBRARY["text"], fontsize=10)

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    draw_panel(ax1, bicone_pts, "bicone", bicone_score)

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    draw_panel(ax2, torus_pts, "torus", torus_score)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    draw_panel(ax3, spindle_pts, "spindle", spindle_score)

    fig.suptitle(f"ℓ={ell}, m={m}  —  bicone {bicone_score:.3f} | "
                 f"torus {torus_score:.3f} | spindle {spindle_score:.3f}",
                 color=LIBRARY["text"], fontsize=12, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130, facecolor=LIBRARY["bg"])
    plt.close(fig)
    return bicone_score, torus_score, spindle_score


def run_all():
    apply_library_theme()
    results = []
    test_modes = []
    for ell in [1, 2, 3, 4]:
        test_modes.append((ell, 0))      # zonal: banded by latitude
        if ell >= 1:
            test_modes.append((ell, ell))  # sectoral: petals around equator
        if ell >= 2:
            test_modes.append((ell, 1))    # tesseral

    print("Cipher cymatic eigenmode-match test (three-way)")
    print(f"Output dir: {OUTPUT_DIR}\n")
    print(f"{'mode':>10} {'bicone':>10} {'torus':>10} {'spindle':>10} {'winner':>10}")
    print("-" * 55)

    for (ell, m) in test_modes:
        out_path = OUTPUT_DIR / f"mode_l{ell}_m{m}.png"
        b_score, t_score, s_score = render_comparison_panel(ell, m, out_path)
        scores = {"bicone": b_score, "torus": t_score, "spindle": s_score}
        valid = {k: v for k, v in scores.items() if not math.isnan(v)}
        winner = max(valid, key=valid.get) if valid else "N/A"
        results.append((ell, m, b_score, t_score, s_score, winner))
        print(f"  ℓ={ell}, m={m:>2} {b_score:>10.4f} {t_score:>10.4f} "
              f"{s_score:>10.4f} {winner:>10}")

    # Summary table
    summary_lines = []
    summary_lines.append("Cipher cymatic eigenmode-match — three-way summary")
    summary_lines.append("=" * 84)
    summary_lines.append("")
    summary_lines.append("Metric: mean normalized |Re(Y_ℓ^m)|² at prediction points.")
    summary_lines.append("Higher = better alignment with wave-energy concentration.")
    summary_lines.append("Renderings: bicone (sphere), torus (donut), spindle (genus-0 with conical cusp).")
    summary_lines.append("")
    summary_lines.append(f"{'ℓ':>3} {'m':>3} {'mode_type':>18} "
                         f"{'bicone':>10} {'torus':>10} {'spindle':>10} {'winner':>10}")
    summary_lines.append("-" * 84)
    for (ell, m, bs, ts, ss, win) in results:
        if m == 0:
            mt = "zonal (banded)"
        elif m == ell:
            mt = "sectoral (petals)"
        else:
            mt = "tesseral (mixed)"
        summary_lines.append(f"{ell:>3} {m:>3} {mt:>18} "
                             f"{bs:>10.4f} {ts:>10.4f} {ss:>10.4f} {win:>10}")

    summary_lines.append("")
    summary_lines.append("Aggregate by mode type:")
    by_type = {"zonal": [], "sectoral": [], "tesseral": []}
    for (ell, m, bs, ts, ss, win) in results:
        if m == 0: by_type["zonal"].append((bs, ts, ss, win))
        elif m == ell: by_type["sectoral"].append((bs, ts, ss, win))
        else: by_type["tesseral"].append((bs, ts, ss, win))
    for mt, group in by_type.items():
        if not group:
            continue
        bs_avg = np.mean([g[0] for g in group])
        ts_avg = np.mean([g[1] for g in group])
        ss_avg = np.mean([g[2] for g in group])
        wins_b = sum(1 for g in group if g[3] == "bicone")
        wins_t = sum(1 for g in group if g[3] == "torus")
        wins_s = sum(1 for g in group if g[3] == "spindle")
        summary_lines.append(f"  {mt:>18}: bicone={bs_avg:.4f}({wins_b}), "
                             f"torus={ts_avg:.4f}({wins_t}), "
                             f"spindle={ss_avg:.4f}({wins_s})")

    # Save summary
    summary_path = OUTPUT_DIR / "summary.txt"
    summary_path.write_text("\n".join(summary_lines))
    print(f"\nSummary written: {summary_path}")
    print("\n" + "\n".join(summary_lines[-12:]))


if __name__ == "__main__":
    run_all()
