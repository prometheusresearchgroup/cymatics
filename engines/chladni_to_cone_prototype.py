"""Chladni plate → cone projection → cipher overlay prototype.

Purpose: test whether cipher's predicted per-electron positions for an
element match the cymatic peak positions of a vibrating circular plate
at some driving frequency, when the flat-plate pattern is projected onto
the C_potential's conical geometry by "pulling the center down."

User 2026-05-20 thought experiment:
  "Lets also consider the flat plane image, and if there is a way to pull
  the center down into the cone's geometry (the final image), would the
  shapes conform to the different space?"

Companion to [[electron-as-frequency-peak]] memory:
  electrons are standing-wave peaks, not particles. Cymatic systems
  produce standing-wave peaks in fluid/plate substrates. If cipher's
  bicone is the standing-wave geometry of bound-electron envelopes, the
  cymatic peak positions at the appropriate driving frequency should
  match cipher's electron positions for the corresponding element.

The math:
  Circular clamped/free plate, axisymmetric thin-plate approximation:
    w(r, theta, t) = J_m(k * r) * [A*cos(m*theta) + B*sin(m*theta)] * cos(omega*t)
  Mode (m, n): m = angular order, n = radial order
    k_{m,n} satisfies J_m(k * R) = 0 (clamped edge) OR J_m'(k * R) = 0 (free edge)
  Driving frequency omega_{m,n} = c * k_{m,n}, where c is wave speed.

  We pick mode (m, n), compute the spatial pattern, find local maxima
  of |w| as peaks, and report (r_i, theta_i, z_i_after_cone_projection).

Cone projection ("pull the center down"):
  Flat disk: radius R, all points at z = 0.
  Inverted cone: apex at (0, 0, -h), base at z = 0 with radius R.
  Mapping: (r, theta, 0)  ->  (r, theta, -h * (1 - r/R))
    -> point at center (r=0) drops to apex (z = -h)
    -> point at edge (r=R) stays at z = 0
  Note: lateral 2D positions are preserved; only z changes.
  This produces "deep electrons densely packed near apex" automatically
  because flat-plate peaks at small r get squeezed onto the narrow part
  of the cone, while peaks at large r stay spread on the wide base.

Cipher comparison:
  For chosen element Z, load cipher's per-electron positions via
  canonical_pts stacked per shell on the K-nacci ladder.

Output:
  analyses/chladni_cone_prototype/
    chladni_mode_<m>_<n>.png        Flat 2D Chladni pattern + peaks
    cone_projection_<m>_<n>.png     3D cone with projected peaks
    side_by_side_<m>_<n>_Z_<Z>.png  Combined view + cipher overlay for element Z

Hosted as a CLI prototype.  Modular for future port to interactive web app.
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
from scipy.special import jn, jn_zeros

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from _v13_common import (  # noqa: E402
    K_NACCI_LADDER,
    LIBRARY,
    apply_library_theme,
    canonical_pts,
    load_element_v13,
)

REPO_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = REPO_ROOT / "analyses" / "chladni_cone_prototype"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Plate eigenmode math (circular clamped plate, axisymmetric thin plate)
# ---------------------------------------------------------------------------

def k_mn(m: int, n: int, R: float = 1.0) -> float:
    """Wave number for mode (m, n) on a circular plate, clamped boundary.

    Uses the n-th zero of the Bessel function J_m, divided by R.
    Returns k such that J_m(k * R) = 0.
    """
    zeros = jn_zeros(m, n)
    return zeros[n - 1] / R


def chladni_amplitude(m: int, n: int, r: np.ndarray, theta: np.ndarray,
                      R: float = 1.0) -> np.ndarray:
    """Spatial amplitude w(r, theta) for circular plate mode (m, n).

    w(r, theta) = J_m(k * r) * cos(m * theta)
    Only the radial * cos component (the sin component is a phase-rotated copy).
    """
    k = k_mn(m, n, R)
    return jn(m, k * r) * np.cos(m * theta)


def sample_pattern(m: int, n: int, R: float = 1.0, grid_size: int = 200):
    """Sample mode (m, n) on a Cartesian grid covering the disk."""
    x = np.linspace(-R, R, grid_size)
    y = np.linspace(-R, R, grid_size)
    X, Y = np.meshgrid(x, y)
    Rmat = np.sqrt(X ** 2 + Y ** 2)
    Theta = np.arctan2(Y, X)
    W = chladni_amplitude(m, n, Rmat, Theta, R)
    # Mask outside the disk
    W = np.where(Rmat <= R, W, np.nan)
    return X, Y, W


# ---------------------------------------------------------------------------
# Peak extraction
# ---------------------------------------------------------------------------

def find_peaks_2d(X, Y, W, min_amplitude_frac: float = 0.3):
    """Find local maxima of |W| as peaks.  Returns list of (r, theta, amp)."""
    abs_W = np.abs(W)
    valid = ~np.isnan(W)
    # Local maxima: pixel is greater than all 8 neighbors
    peaks_mask = np.zeros_like(abs_W, dtype=bool)
    for i in range(1, abs_W.shape[0] - 1):
        for j in range(1, abs_W.shape[1] - 1):
            if not valid[i, j]:
                continue
            v = abs_W[i, j]
            if v < min_amplitude_frac * np.nanmax(abs_W):
                continue
            # Check 8 neighbors
            neighborhood = abs_W[i-1:i+2, j-1:j+2]
            if v >= np.nanmax(neighborhood):
                peaks_mask[i, j] = True
    pi, pj = np.where(peaks_mask)
    peaks = []
    for i, j in zip(pi, pj):
        x = X[i, j]
        y = Y[i, j]
        r = math.sqrt(x ** 2 + y ** 2)
        theta = math.atan2(y, x)
        amp = W[i, j]
        peaks.append((r, theta, amp))
    return peaks


# ---------------------------------------------------------------------------
# Cone projection
# ---------------------------------------------------------------------------

def project_onto_cone(peaks, R: float = 1.0, h: float = 1.0):
    """Pull the center down into a cone with apex at (0, 0, -h).

    (r, theta, z=0) -> (r, theta, -h * (1 - r/R))
    """
    cone_peaks = []
    for r, theta, amp in peaks:
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        z = -h * (1.0 - r / R)
        cone_peaks.append((x, y, z, amp))
    return cone_peaks


# ---------------------------------------------------------------------------
# Cipher reference positions
# ---------------------------------------------------------------------------

def cipher_positions(Z: int):
    """Return cipher's per-electron 3D positions for element Z.

    Uses canonical_pts stacked per shell on K-nacci ladder.
    Per [[feedback_cipher_per_electron_not_block_shell]]:
    each electron is one independent 3D point.
    """
    el = load_element_v13(Z)
    if el is None:
        return None, None
    positions = []
    for sh in el.shells:
        rung_idx = min(sh.K_ladder_position, len(K_NACCI_LADDER) - 1)
        r_rung = float(K_NACCI_LADDER[rung_idx])
        pts = canonical_pts(sh.occupancy, r=r_rung)
        if pts.size:
            positions.append(pts)
    if not positions:
        return np.empty((0, 3)), el
    return np.vstack(positions), el


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

def render_flat_chladni(m: int, n: int, X, Y, W, peaks, output_path):
    apply_library_theme()
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=LIBRARY["bg"])
    # Heatmap of |W| with nodal lines emphasized
    im = ax.imshow(W, extent=(X.min(), X.max(), Y.min(), Y.max()),
                   cmap="RdBu_r", origin="lower", aspect="equal",
                   vmin=-np.nanmax(np.abs(W)), vmax=np.nanmax(np.abs(W)))
    # Nodal lines as contours at W=0
    ax.contour(X, Y, W, levels=[0], colors=[LIBRARY["text"]], linewidths=0.6,
               alpha=0.7)
    # Peaks
    if peaks:
        rs = [p[0] for p in peaks]
        thetas = [p[1] for p in peaks]
        xs = [r * math.cos(t) for r, t in zip(rs, thetas)]
        ys = [r * math.sin(t) for r, t in zip(rs, thetas)]
        amps = [p[2] for p in peaks]
        # Color by sign
        colors = [LIBRARY["accent"] if a > 0 else LIBRARY["blue_light"] for a in amps]
        ax.scatter(xs, ys, c=colors, s=60, edgecolors=LIBRARY["text"],
                   linewidths=0.7, zorder=3)
    ax.set_title(f"Chladni mode (m={m}, n={n})  —  flat disk\n"
                 f"{len(peaks)} peaks  (k={k_mn(m, n):.3f})",
                 color=LIBRARY["text"])
    ax.set_facecolor(LIBRARY["bg"])
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=LIBRARY["bg"])
    plt.close(fig)


def render_cone_projection(m: int, n: int, cone_peaks, output_path,
                           R: float = 1.0, h: float = 1.0):
    apply_library_theme()
    fig = plt.figure(figsize=(8, 8), facecolor=LIBRARY["bg"])
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(LIBRARY["bg"])
    # Draw cone wireframe (apex DOWN at z=-h)
    theta_grid = np.linspace(0, 2 * np.pi, 36)
    r_grid = np.linspace(0, R, 12)
    THETA, RR = np.meshgrid(theta_grid, r_grid)
    XS = RR * np.cos(THETA)
    YS = RR * np.sin(THETA)
    ZS = -h * (1.0 - RR / R)
    ax.plot_wireframe(XS, YS, ZS, color=LIBRARY["border_light"], alpha=0.35,
                      linewidth=0.5)
    # Peaks
    if cone_peaks:
        xs = [p[0] for p in cone_peaks]
        ys = [p[1] for p in cone_peaks]
        zs = [p[2] for p in cone_peaks]
        amps = [p[3] for p in cone_peaks]
        colors = [LIBRARY["accent"] if a > 0 else LIBRARY["blue_light"] for a in amps]
        ax.scatter(xs, ys, zs, c=colors, s=70, edgecolors=LIBRARY["text"],
                   linewidths=0.6)
    # Apex marker (nucleus)
    ax.scatter([0], [0], [-h], c=LIBRARY["accent"], s=140, marker="*",
               edgecolors=LIBRARY["text"], linewidths=0.8)
    ax.set_title(f"Mode (m={m}, n={n}) projected onto cone\n"
                 f"apex (nucleus) at z=-{h:.1f}, base at z=0",
                 color=LIBRARY["text"])
    ax.set_axis_off()
    try:
        ax.set_box_aspect((1, 1, 0.7))
    except Exception:
        pass
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=LIBRARY["bg"])
    plt.close(fig)


def render_side_by_side(m: int, n: int, X, Y, W, peaks, cone_peaks,
                        Z: int = None, cipher_pts=None, el=None,
                        output_path=None, R: float = 1.0, h: float = 1.0):
    apply_library_theme()
    fig = plt.figure(figsize=(18, 7), facecolor=LIBRARY["bg"])
    # Panel 1: flat Chladni
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(W, extent=(X.min(), X.max(), Y.min(), Y.max()),
               cmap="RdBu_r", origin="lower", aspect="equal",
               vmin=-np.nanmax(np.abs(W)), vmax=np.nanmax(np.abs(W)))
    ax1.contour(X, Y, W, levels=[0], colors=[LIBRARY["text"]], linewidths=0.5,
                alpha=0.6)
    if peaks:
        xs = [p[0] * math.cos(p[1]) for p in peaks]
        ys = [p[0] * math.sin(p[1]) for p in peaks]
        colors = [LIBRARY["accent"] if p[2] > 0 else LIBRARY["blue_light"] for p in peaks]
        ax1.scatter(xs, ys, c=colors, s=50, edgecolors=LIBRARY["text"],
                    linewidths=0.5, zorder=3)
    ax1.set_title(f"Flat Chladni (m={m}, n={n})\n{len(peaks)} peaks",
                  color=LIBRARY["text"])
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_facecolor(LIBRARY["bg"])

    # Panel 2: cone projection
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax2.set_facecolor(LIBRARY["bg"])
    theta_grid = np.linspace(0, 2 * np.pi, 36)
    r_grid = np.linspace(0, R, 12)
    THETA, RR = np.meshgrid(theta_grid, r_grid)
    XS = RR * np.cos(THETA); YS = RR * np.sin(THETA)
    ZS = -h * (1.0 - RR / R)
    ax2.plot_wireframe(XS, YS, ZS, color=LIBRARY["border_light"], alpha=0.3,
                       linewidth=0.4)
    if cone_peaks:
        xs = [p[0] for p in cone_peaks]
        ys = [p[1] for p in cone_peaks]
        zs = [p[2] for p in cone_peaks]
        colors = [LIBRARY["accent"] if p[3] > 0 else LIBRARY["blue_light"] for p in cone_peaks]
        ax2.scatter(xs, ys, zs, c=colors, s=60, edgecolors=LIBRARY["text"],
                    linewidths=0.5)
    ax2.scatter([0], [0], [-h], c=LIBRARY["accent"], s=140, marker="*",
                edgecolors=LIBRARY["text"], linewidths=0.7)
    ax2.set_title("Cone projection\n(center pulled down to apex)",
                  color=LIBRARY["text"])
    ax2.set_axis_off()
    try: ax2.set_box_aspect((1, 1, 0.7))
    except Exception: pass

    # Panel 3: cipher prediction for element Z
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.set_facecolor(LIBRARY["bg"])
    if cipher_pts is not None and len(cipher_pts):
        # Normalize cipher positions to roughly the cone scale
        max_extent = float(np.abs(cipher_pts).max())
        scale = R / max(max_extent, 1.0)
        cp = cipher_pts * scale
        ax3.scatter(cp[:, 0], cp[:, 1], cp[:, 2],
                    c=LIBRARY["gold"], s=70, edgecolors=LIBRARY["text"],
                    linewidths=0.5)
        # Nucleus at origin (bicone center)
        ax3.scatter([0], [0], [0], c=LIBRARY["accent"], s=140, marker="*",
                    edgecolors=LIBRARY["text"], linewidths=0.7)
        # Bicone wireframe outline
        for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            ax3.plot([0, R * math.cos(ang)], [0, R * math.sin(ang)],
                     [R, 0], color=LIBRARY["border_light"], alpha=0.3,
                     linewidth=0.4)
            ax3.plot([0, R * math.cos(ang)], [0, R * math.sin(ang)],
                     [-R, 0], color=LIBRARY["border_light"], alpha=0.3,
                     linewidth=0.4)
        title3 = f"Cipher: {el.symbol} (Z={Z})\n{len(cipher_pts)} electron-peaks"
    else:
        title3 = f"Cipher: Z={Z} unavailable"
    ax3.set_title(title3, color=LIBRARY["text"])
    ax3.set_axis_off()
    try: ax3.set_box_aspect((1, 1, 0.7))
    except Exception: pass

    fig.suptitle(f"Chladni → Cone → Cipher  —  mode (m={m}, n={n})  vs  element Z={Z}",
                 color=LIBRARY["text"], fontsize=13, y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=LIBRARY["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Modes to render (a survey across low + mid order)
# ---------------------------------------------------------------------------

def survey_modes():
    """Generate a survey of (m, n) modes with their peak counts.

    Lists fundamental and low-order modes that the prototype renders.
    """
    modes = []
    for m in range(0, 6):
        for n in range(1, 4):
            modes.append((m, n))
    return modes


def render_survey_table(modes, output_path):
    apply_library_theme()
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=LIBRARY["bg"])
    rows = []
    for m, n in modes:
        X, Y, W = sample_pattern(m, n, grid_size=120)
        peaks = find_peaks_2d(X, Y, W)
        rows.append([m, n, len(peaks), f"{k_mn(m, n):.3f}"])
    # Plot as text table on figure
    ax.axis("off")
    col_labels = ["m", "n", "peak count", "k_{m,n}"]
    cell_text = [[str(r[0]), str(r[1]), str(r[2]), r[3]] for r in rows]
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc="center",
                   cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.0, 1.5)
    # Style
    for k, cell in tbl.get_celld().items():
        cell.set_edgecolor(LIBRARY["border_light"])
        cell.set_facecolor(LIBRARY["bg_card"])
        cell.get_text().set_color(LIBRARY["text"])
    ax.set_title("Chladni mode survey — circular plate (clamped edge)",
                 color=LIBRARY["text"])
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=LIBRARY["bg"])
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# Main: render a survey of modes + side-by-side comparison for a few elements
# ---------------------------------------------------------------------------

def main():
    print("Chladni → cone → cipher prototype")
    R = 1.0
    h = 1.0

    # Survey table
    modes = survey_modes()
    print(f"  Survey: {len(modes)} modes")
    rows = render_survey_table(modes, OUTPUT_DIR / "mode_survey_table.png")
    print(f"  Wrote: mode_survey_table.png")

    # Render individual modes (selected interesting ones)
    selected_modes = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1),
                      (0, 2), (1, 2), (2, 2), (3, 2)]
    for m, n in selected_modes:
        X, Y, W = sample_pattern(m, n, grid_size=200)
        peaks = find_peaks_2d(X, Y, W)
        cone_peaks = project_onto_cone(peaks, R=R, h=h)
        render_flat_chladni(m, n, X, Y, W, peaks,
                            OUTPUT_DIR / f"chladni_flat_m{m}_n{n}.png")
        render_cone_projection(m, n, cone_peaks,
                               OUTPUT_DIR / f"cone_projection_m{m}_n{n}.png",
                               R=R, h=h)
        print(f"  Mode (m={m}, n={n}): {len(peaks)} peaks rendered")

    # Side-by-side comparisons: matched element by peak count to mode
    # We pick a few canonical elements and render each against a mode
    # whose peak count is close.
    pairs = [
        # (Z, m, n) — chosen so mode peak-count is in the neighborhood of Z's electron count
        (1, 0, 1),     # H, 1 electron
        (2, 1, 1),     # He, 2 electrons
        (6, 3, 1),     # C, 6 electrons
        (8, 4, 1),     # O, 8 electrons
        (10, 5, 1),    # Ne, 10 electrons
        (18, 4, 2),    # Ar
        (29, 5, 2),    # Cu
    ]
    for Z, m, n in pairs:
        X, Y, W = sample_pattern(m, n, grid_size=200)
        peaks = find_peaks_2d(X, Y, W)
        cone_peaks = project_onto_cone(peaks, R=R, h=h)
        cipher_pts, el = cipher_positions(Z)
        out_path = OUTPUT_DIR / f"side_by_side_Z{Z:03d}_{el.symbol if el else 'X'}_m{m}_n{n}.png"
        render_side_by_side(m, n, X, Y, W, peaks, cone_peaks,
                            Z=Z, cipher_pts=cipher_pts, el=el,
                            output_path=out_path, R=R, h=h)
        print(f"  Side-by-side: Z={Z} {el.symbol if el else '?'} vs mode (m={m}, n={n})  "
              f"(plate peaks={len(peaks)}, cipher peaks={len(cipher_pts)})")

    print(f"\nAll outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
