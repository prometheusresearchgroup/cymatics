"""V4 — Side-by-side 2D Chladni + 3D spherical harmonic + cipher polyhedron.

Per user 2026-05-20 request: for the application we're building, having
BOTH the 2D flat-plate Chladni rendering AND the 3D spherical rendering of
the frequency would be instructive.

For each (ℓ, m) mode we render three panels:
  Panel A — 2D Chladni pattern on a circular plate (classic experiment)
            Eigenmode w(r, θ) = J_m(k * r) · cos(m * θ); m=angular order,
            n=radial node count.  The 2D and 3D problems are different
            physics but share the angular structure.
  Panel B — 3D Re(Y_ℓᵐ) on a sphere with nodal-line emphasis (the spherical
            analog of the Chladni pattern, signed amplitude with diverging
            colormap).
  Panel C — Cipher's polyhedral arrangement for the corresponding occupancy
            (overlay only the discrete electron-peak positions).

Modular for future port to interactive web tool (sliders for ℓ, m, n_radial).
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
from scipy.special import jn, jn_zeros, sph_harm_y as _sph_harm_y


def sph_harm(m, ell, phi, theta):
    return _sph_harm_y(ell, m, theta, phi)


SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from _v13_common import (  # noqa: E402
    LIBRARY,
    apply_library_theme,
    canonical_pts,
    load_element_v13,
)

REPO_ROOT = SCRIPTS_DIR.parent
OUTPUT_DIR = REPO_ROOT / "analyses" / "spherical_harmonic_cipher_prototype_v4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2D Chladni plate (circular, clamped)
# ---------------------------------------------------------------------------

def chladni_2d_pattern(m: int, n: int, R: float = 1.0, grid_size: int = 200):
    """2D circular plate eigenmode w(r, θ) = J_m(k_{m,n} * r) · cos(m * θ).

    m = angular order  (matches m in spherical harmonics)
    n = radial node count
    """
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


def render_chladni_2d(ax, m: int, n: int, R: float = 1.0):
    X, Y, W = chladni_2d_pattern(m, n, R)
    max_amp = np.nanmax(np.abs(W))
    if max_amp < 1e-12:
        max_amp = 1.0
    im = ax.imshow(W / max_amp, extent=(-R, R, -R, R), cmap="RdBu_r",
                   origin="lower", aspect="equal", vmin=-1, vmax=1)
    # Nodal lines (zero contours)
    ax.contour(X, Y, W, levels=[0], colors=[LIBRARY["text"]], linewidths=0.7,
               alpha=0.85)
    # Disk outline
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(R * np.cos(theta), R * np.sin(theta),
            color=LIBRARY["text"], linewidth=0.8, alpha=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-1.15 * R, 1.15 * R)
    ax.set_ylim(-1.15 * R, 1.15 * R)
    ax.set_facecolor(LIBRARY["bg"])
    ax.set_title(f"2D Chladni  m={m}, n={n}",
                 color=LIBRARY["text"], fontsize=10)


# ---------------------------------------------------------------------------
# 3D spherical harmonic on sphere
# ---------------------------------------------------------------------------

def sample_sphere(n_theta: int = 80, n_phi: int = 160):
    theta = np.linspace(0, math.pi, n_theta)
    phi = np.linspace(0, 2 * math.pi, n_phi)
    THETA, PHI = np.meshgrid(theta, phi, indexing="ij")
    X = np.sin(THETA) * np.cos(PHI)
    Y = np.sin(THETA) * np.sin(PHI)
    Z = np.cos(THETA)
    return THETA, PHI, X, Y, Z


def real_sph_harm(ell, m, THETA, PHI):
    Y = sph_harm(abs(m), ell, PHI, THETA)
    if m > 0:
        return math.sqrt(2.0) * np.real(Y)
    elif m < 0:
        return math.sqrt(2.0) * np.imag(Y)
    else:
        return np.real(Y)


def render_sph_harm_3d(ax, ell: int, m: int, cipher_pts=None):
    THETA, PHI, X, Y, Z = sample_sphere()
    real_Y = real_sph_harm(ell, m, THETA, PHI)
    max_amp = np.max(np.abs(real_Y))
    if max_amp < 1e-12:
        # Y_0^0 is constant — render uniform blue
        ax.plot_surface(X, Y, Z, rcount=40, ccount=80,
                        color=LIBRARY["blue"], alpha=0.4,
                        edgecolor="none", shade=False)
    else:
        normed = real_Y / max_amp
        facecolors = plt.cm.RdBu_r((normed + 1) / 2)
        ax.plot_surface(X, Y, Z, rcount=40, ccount=80,
                        facecolors=facecolors, alpha=0.88,
                        edgecolor="none", shade=False)
        # Nodal line points
        nodal_mask = np.abs(real_Y) < 0.04 * max_amp
        if nodal_mask.any():
            ax.scatter(X[nodal_mask], Y[nodal_mask], Z[nodal_mask],
                       c=LIBRARY["text"], s=0.6, alpha=0.7)
    if cipher_pts is not None and len(cipher_pts):
        cp = cipher_pts / np.maximum(np.linalg.norm(cipher_pts, axis=1,
                                                    keepdims=True), 1e-12)
        ax.scatter(cp[:, 0] * 1.12, cp[:, 1] * 1.12, cp[:, 2] * 1.12,
                   c=LIBRARY["gold"], s=70, marker="o",
                   edgecolors=LIBRARY["text"], linewidths=0.6, zorder=4)
    ax.set_axis_off()
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_zlim(-1.3, 1.3)
    try: ax.set_box_aspect((1, 1, 1))
    except Exception: pass
    ax.set_title(f"3D sphere  Re(Y_{ell}^{m})",
                 color=LIBRARY["text"], fontsize=10)


# ---------------------------------------------------------------------------
# Cipher polyhedron panel
# ---------------------------------------------------------------------------

def render_cipher_polyhedron(ax, n_electrons: int):
    pts = canonical_pts(n_electrons, r=1.0)
    if pts.size == 0:
        ax.set_title(f"cipher: 0 electrons",
                     color=LIBRARY["text"], fontsize=10)
        ax.set_axis_off()
        return
    cp = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
    # Faint unit sphere
    theta = np.linspace(0, math.pi, 30)
    phi = np.linspace(0, 2 * math.pi, 60)
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    X = np.sin(TH) * np.cos(PH); Y = np.sin(TH) * np.sin(PH); Z = np.cos(TH)
    ax.plot_wireframe(X, Y, Z, color=LIBRARY["border_light"],
                      rcount=10, ccount=20, alpha=0.2, linewidth=0.3)
    ax.scatter(cp[:, 0], cp[:, 1], cp[:, 2],
               c=LIBRARY["gold"], s=85, edgecolors=LIBRARY["text"],
               linewidths=0.7, zorder=3)
    if len(cp) >= 4:
        from scipy.spatial import ConvexHull
        try:
            hull = ConvexHull(cp)
            for simplex in hull.simplices:
                tri = np.append(simplex, simplex[0])
                ax.plot(cp[tri, 0], cp[tri, 1], cp[tri, 2],
                        color=LIBRARY["gold"], alpha=0.45, linewidth=0.6)
        except Exception:
            pass
    elif len(cp) == 2:
        ax.plot(cp[:, 0], cp[:, 1], cp[:, 2], color=LIBRARY["gold"],
                alpha=0.6, linewidth=0.9)
    elif len(cp) == 3:
        ax.plot(np.append(cp[:, 0], cp[0, 0]),
                np.append(cp[:, 1], cp[0, 1]),
                np.append(cp[:, 2], cp[0, 2]),
                color=LIBRARY["gold"], alpha=0.5, linewidth=0.7)
    ax.set_axis_off()
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_zlim(-1.3, 1.3)
    try: ax.set_box_aspect((1, 1, 1))
    except Exception: pass
    ax.set_title(f"cipher polyhedron: n={n_electrons}",
                 color=LIBRARY["text"], fontsize=10)


# ---------------------------------------------------------------------------
# Side-by-side: 2D Chladni + 3D Y_ℓᵐ + cipher polyhedron
# ---------------------------------------------------------------------------

def render_triplet(m: int, n_radial: int, ell: int, m_sph: int,
                   n_cipher: int, label: str, output_path):
    apply_library_theme()
    fig = plt.figure(figsize=(15, 5), facecolor=LIBRARY["bg"])
    ax1 = fig.add_subplot(1, 3, 1)
    render_chladni_2d(ax1, m, n_radial)
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax2.set_facecolor(LIBRARY["bg"])
    cipher_pts = canonical_pts(n_cipher, r=1.0) if n_cipher else None
    render_sph_harm_3d(ax2, ell, m_sph, cipher_pts=cipher_pts)
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.set_facecolor(LIBRARY["bg"])
    render_cipher_polyhedron(ax3, n_cipher)
    fig.suptitle(f"{label}",
                 color=LIBRARY["text"], fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170, facecolor=LIBRARY["bg"])
    plt.close(fig)


def render_per_element_v4(Z: int, output_path):
    apply_library_theme()
    el = load_element_v13(Z)
    if el is None:
        return None
    block_to_ell = {"s": 0, "p": 1, "d": 2, "f": 3}
    n_shells = len(el.shells)
    cols = 3
    rows = n_shells
    fig = plt.figure(figsize=(15, 4.5 * rows), facecolor=LIBRARY["bg"])
    for sh_idx, sh in enumerate(el.shells):
        ell = block_to_ell.get(sh.block, 0)
        m_sph = ell  # display Re(Y_ℓ^ℓ); for ell=0, m_sph=0 (uniform)
        # 2D Chladni: use m = ell, n=1 (radial fundamental)
        m_2d = max(1, ell)  # m=0 in 2D gives circular Bessel J_0 (axisymmetric)
        n_2d = 1
        cipher_pts = canonical_pts(sh.occupancy, r=1.0)
        ax1 = fig.add_subplot(rows, cols, sh_idx * cols + 1)
        # For ℓ=0 (s shell), show a low-order Chladni for visual reference
        if ell == 0:
            render_chladni_2d(ax1, 0, 1)
            ax1.set_title(f"{sh.subshell}  (ℓ=0)  →  2D ref: J_0 fundamental",
                          color=LIBRARY["text"], fontsize=10)
        else:
            render_chladni_2d(ax1, ell, 1)
            ax1.set_title(f"{sh.subshell}  (ℓ={ell})  →  2D Chladni m={ell}, n=1",
                          color=LIBRARY["text"], fontsize=10)
        ax2 = fig.add_subplot(rows, cols, sh_idx * cols + 2, projection="3d")
        ax2.set_facecolor(LIBRARY["bg"])
        render_sph_harm_3d(ax2, ell, m_sph if ell > 0 else 0, cipher_pts=cipher_pts)
        ax2.set_title(f"{sh.subshell}  3D Re(Y_{ell}^{m_sph if ell > 0 else 0})  +  cipher",
                      color=LIBRARY["text"], fontsize=10)
        ax3 = fig.add_subplot(rows, cols, sh_idx * cols + 3, projection="3d")
        ax3.set_facecolor(LIBRARY["bg"])
        render_cipher_polyhedron(ax3, sh.occupancy)
        ax3.set_title(f"{sh.subshell}  cipher polyhedron  (occ={sh.occupancy})",
                      color=LIBRARY["text"], fontsize=10)
    fig.suptitle(f"{el.symbol} (Z={Z})  —  per-shell 2D Chladni + 3D sphere + cipher",
                 color=LIBRARY["text"], fontsize=13, y=0.998)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=LIBRARY["bg"])
    plt.close(fig)
    return el


def main():
    print("V4 — 2D Chladni + 3D spherical + cipher overlay")
    print(f"  Output dir: {OUTPUT_DIR}")

    # 1. A survey of triplets across ℓ
    print("\n[1] Survey triplets across ℓ...")
    cases = [
        # (m_2d, n_2d, ell_sph, m_sph, n_cipher, label)
        (0, 1, 0, 0, 2, "s shell (ℓ=0, m=0)  ·  2D J_0 fundamental  ·  cipher antipodal pair"),
        (1, 1, 1, 0, 2, "p² shell (ℓ=1, m=0)  ·  2D m=1, n=1  ·  cipher antipodal pair"),
        (1, 1, 1, 1, 6, "p⁶ full (ℓ=1, m=±1)  ·  2D m=1, n=1  ·  cipher octahedron"),
        (2, 1, 2, 0, 10, "d¹⁰ full (ℓ=2, m=0)  ·  2D m=2, n=1  ·  cipher fib sphere"),
        (2, 1, 2, 2, 10, "d¹⁰ full (ℓ=2, m=2)  ·  2D m=2, n=1  ·  cipher fib sphere"),
        (3, 1, 3, 0, 14, "f¹⁴ full (ℓ=3, m=0)  ·  2D m=3, n=1  ·  cipher fib sphere"),
        (3, 1, 3, 3, 14, "f¹⁴ full (ℓ=3, m=3)  ·  2D m=3, n=1  ·  cipher fib sphere"),
    ]
    for i, (m2d, n2d, ell, msph, ncip, label) in enumerate(cases):
        out = OUTPUT_DIR / f"triplet_{i:02d}_ell{ell}_m{msph}.png"
        render_triplet(m2d, n2d, ell, msph, ncip, label, out)
        print(f"  Wrote: {out.name}")

    # 2. Per-element panels (each shell as a row of three panels)
    print("\n[2] Per-element views...")
    demo_elements = [1, 2, 6, 8, 10, 18, 29, 36, 47]
    for Z in demo_elements:
        el = render_per_element_v4(Z, OUTPUT_DIR / f"per_element_v4_Z{Z:03d}.png")
        if el is not None:
            print(f"  Wrote: per_element_v4_Z{Z:03d}.png  ({el.symbol}, {len(el.shells)} shells)")

    print(f"\nAll outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
