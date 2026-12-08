#!/usr/bin/env python3
"""
engine1_chladni_O_x_gallery.py — cross-element O(x) gallery.

Renders the cipher O(x) = Re(ψ_L + ψ_R) = standing-wave coupling pattern
for all pilot elements side-by-side, in three visualization styles to
expose different aspects of the geometric signature:

  Row 1: Continuous coupling field — red/blue with white nodal lines
         (the current chirality-render style)
  Row 2: Binary sand pattern — classical Chladni look (black = sand bounces,
         white = sand settles at persistent nodes)
  Row 3: Nodal-line contour — technical drawing style (black contour lines
         at O(x) = 0 on white background)

Mesh upgraded to n_radial=64 (4x triangle count vs pilot) for sharper detail.

Discipline: per-element O(x) is the cipher's geometric "dominance" reading —
the integrated coupling of the two equal-amplitude L(s)/R(s) spirals. The
gallery exposes whether each element has a distinct geometric signature
visible to the eye.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import eigsh
from scipy.sparse import diags

_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))

from chladni_ngon_fem import (
    build_ngon_mesh,
    assemble_membrane_matrices,
    apply_dirichlet_bc,
    expand_full_field,
    angular_fourier_spectrum,
)

ELEMENTS = [(1, "H"), (6, "C"), (26, "Fe"), (79, "Au"), (92, "U")]
N_SIDES = 24
N_RADIAL = 64                  # 4x mesh resolution vs pilot
BOUNDARY_RESOLUTION = 32       # = n_radial / 2
N_MODES_TO_SOLVE = 120         # more modes for higher-resolution mesh
EIGENVALUE_DEGENERACY_TOL = 1e-3
NODE_THRESHOLD = 0.05          # |O(x)| < 5% of peak = sand settles

SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")
GALLERY_DIR = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/engine1_chladni_O_x_gallery_5elem")


def solve_plate():
    print(f"[plate] building {N_SIDES}-gon mesh, n_radial={N_RADIAL}")
    pts, tris, bdry_mask = build_ngon_mesh(R=1.0, n_radial=N_RADIAL, n_sides=N_SIDES,
                                            boundary_resolution=BOUNDARY_RESOLUTION)
    print(f"[plate] nodes={len(pts)}, tris={len(tris)}")
    K, M = assemble_membrane_matrices(pts, tris)
    Kr, Mr, idx_int = apply_dirichlet_bc(K, M, bdry_mask)
    M_inv = diags(1.0 / np.array(Mr.sum(axis=1)).flatten())
    M_lump = diags(np.array(Mr.sum(axis=1)).flatten())
    B = (Kr @ M_inv @ Kr).tocsr()
    print(f"[plate] solving eigsh k={N_MODES_TO_SOLVE}...")
    t0 = time.time()
    vals, vecs = eigsh(B, k=N_MODES_TO_SOLVE, M=M_lump.tocsr(), sigma=0.0, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    print(f"[plate] eigsh done in {time.time()-t0:.1f}s")
    return {"pts": pts, "tris": tris, "idx_int": idx_int, "vals": vals, "vecs": vecs}


def classify_with_chiral_pairing(plate):
    pts = plate["pts"]
    idx_int = plate["idx_int"]
    vecs = plate["vecs"]
    vals = plate["vals"]
    n_modes = vecs.shape[1]

    expanded = []
    m_dominants = []
    for k in range(n_modes):
        u_full = expand_full_field(vecs[:, k], idx_int, len(pts))
        spec = angular_fourier_spectrum(u_full, pts, max_m=16)
        expanded.append(u_full)
        m_dominants.append(int(spec["m_dominant"]))

    paired = []
    used = [False] * n_modes
    n_count = {}
    for k in range(n_modes):
        if used[k]: continue
        m_k = m_dominants[k]
        if m_k == 0:
            n_count[0] = n_count.get(0, 0) + 1
            paired.append({"m_u": 0, "n_radial_rank": n_count[0],
                            "cos_vec": expanded[k], "sin_vec": np.zeros_like(expanded[k]),
                            "eigenvalue": vals[k]})
            used[k] = True
            continue
        partner = None
        for j in range(k+1, n_modes):
            if used[j]: continue
            if m_dominants[j] != m_k: continue
            if abs(vals[j] - vals[k]) / max(abs(vals[k]), 1e-12) > EIGENVALUE_DEGENERACY_TOL: continue
            partner = j; break
        if partner is None:
            n_count[m_k] = n_count.get(m_k, 0) + 1
            paired.append({"m_u": m_k, "n_radial_rank": (n_count[m_k]+1)//2,
                            "cos_vec": expanded[k], "sin_vec": np.zeros_like(expanded[k]),
                            "eigenvalue": vals[k]})
            used[k] = True
            continue
        n_count[m_k] = n_count.get(m_k, 0) + 2
        paired.append({"m_u": m_k, "n_radial_rank": (n_count[m_k])//2,
                        "cos_vec": expanded[k], "sin_vec": expanded[partner],
                        "eigenvalue": 0.5*(vals[k]+vals[partner])})
        used[k] = True; used[partner] = True
    return paired


def find_pair(paired, m_u, m_v):
    target_n = 1 if m_v == 0 else (2 if m_v == 2 else m_v + 1)
    for p in paired:
        if p["m_u"] == m_u and p["n_radial_rank"] == target_n: return p
    return None


def load_cipher_modes(Z):
    with SIG_JSON.open() as f: d = json.load(f)
    for elem in d["elements"]:
        if elem["Z"] == Z: return sorted({(m["m_u"], m["m_v"]) for m in elem["modes"]})
    return []


def compute_O_x(plate, paired, cipher_modes):
    """Return O(x) = Re(ψ_L + ψ_R) = sqrt(2) * Σ v_cos_k for the cipher catalog."""
    pts = plate["pts"]
    L_total = np.zeros(len(pts), dtype=complex)
    R_total = np.zeros(len(pts), dtype=complex)
    for (m_u, m_v) in cipher_modes:
        p = find_pair(paired, m_u, m_v)
        if p is None: continue
        v_cos = p["cos_vec"]; v_sin = p["sin_vec"]
        amax = max(np.max(np.abs(v_cos)), np.max(np.abs(v_sin)), 1e-12)
        v_cos = v_cos / amax; v_sin = v_sin / amax
        psi_L = (v_cos + 1j * v_sin) / math.sqrt(2.0)
        psi_R = (v_cos - 1j * v_sin) / math.sqrt(2.0)
        L_total = L_total + psi_L
        R_total = R_total + psi_R
    O = (L_total + R_total).real
    if np.max(np.abs(O)) > 0:
        O = O / np.max(np.abs(O))
    return O


def render_gallery(plate, paired, out_path):
    pts = plate["pts"]; tris = plate["tris"]
    triang = Triangulation(pts[:, 0], pts[:, 1], tris)

    fig = plt.figure(figsize=(4.0 * len(ELEMENTS) + 1.0, 12.5), facecolor="white")

    gallery_data = []
    for col_idx, (Z, sym) in enumerate(ELEMENTS):
        cipher_modes = load_cipher_modes(Z)
        O = compute_O_x(plate, paired, cipher_modes)
        gallery_data.append({"Z": Z, "sym": sym, "cipher_modes": cipher_modes, "O": O})

    # Row 1: continuous coupling field
    for col_idx, d in enumerate(gallery_data):
        ax = fig.add_subplot(3, len(ELEMENTS), col_idx + 1)
        ax.tripcolor(triang, d["O"], shading="gouraud", cmap="RdBu_r",
                      vmin=-1.0, vmax=1.0)
        ax.tricontour(triang, d["O"], levels=[0.0], colors=["white"], linewidths=0.7)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Z={d['Z']} {d['sym']}  ({len(d['cipher_modes'])} modes)",
                      fontsize=11, fontweight="bold")
        if col_idx == 0:
            ax.set_ylabel("continuous\nO(x) field\n(red/blue, white = nodes)",
                          fontsize=10, rotation=0, ha="right", va="center", labelpad=50)

    # Row 2: binary sand pattern (classical Chladni look)
    for col_idx, d in enumerate(gallery_data):
        ax = fig.add_subplot(3, len(ELEMENTS), len(ELEMENTS) + col_idx + 1)
        # Where |O| < threshold = sand settles (white); else dark
        sand = np.where(np.abs(d["O"]) < NODE_THRESHOLD, 1.0, 0.0)
        ax.tripcolor(triang, sand, shading="flat", cmap="Greys_r",
                      vmin=0.0, vmax=1.0)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel("binary sand\npattern\n(|O| < 5% = sand\nsettles, white)",
                          fontsize=10, rotation=0, ha="right", va="center", labelpad=50)

    # Row 3: nodal-line contour (technical drawing)
    for col_idx, d in enumerate(gallery_data):
        ax = fig.add_subplot(3, len(ELEMENTS), 2 * len(ELEMENTS) + col_idx + 1)
        ax.set_facecolor("white")
        # White background; draw zero contour
        ax.tricontour(triang, d["O"], levels=[0.0], colors=["black"], linewidths=1.0)
        # Draw plate outline
        # Find boundary by extracting edge of triangulation
        from matplotlib.patches import Polygon
        # 24-gon outline at R=1
        angles = np.linspace(0, 2 * math.pi, N_SIDES + 1)
        outline = np.column_stack([np.cos(angles), np.sin(angles)])
        ax.add_patch(Polygon(outline, fill=False, edgecolor="grey", linewidth=0.5))
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel("nodal-line\ncontour\n(zeros of O(x),\nplate outline grey)",
                          fontsize=10, rotation=0, ha="right", va="center", labelpad=50)

    fig.suptitle(
        f"Cipher O(x) cross-element gallery — n_radial={N_RADIAL} 24-gon clamped plate\n"
        f"O(x) = Re(ψ_L + ψ_R) = standing-wave coupling of L(s)/R(s) spirals — cipher's per-element geometric signature",
        fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0.06, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return gallery_data


def main():
    print(f"=== Engine 1 Chladni cross-element O(x) gallery ===")
    plate = solve_plate()
    paired = classify_with_chiral_pairing(plate)
    n_pairs = sum(1 for p in paired if np.any(p["sin_vec"]))
    n_single = sum(1 for p in paired if not np.any(p["sin_vec"]))
    print(f"[classify] {n_pairs} chiral pairs + {n_single} unpaired modes")

    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    gallery_png = GALLERY_DIR / f"O_x_gallery_5elem_nrad{N_RADIAL}.png"
    gallery_data = render_gallery(plate, paired, gallery_png)
    print(f"[gallery] wrote {gallery_png}")

    # Per-element analytic readout — count nodal lines, dominant symmetry
    summary = []
    for d in gallery_data:
        O = d["O"]
        # Sample around a mid-radius circle to detect angular symmetry
        pts = plate["pts"]
        r = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
        theta = np.arctan2(pts[:, 1], pts[:, 0])
        mid_band = (r > 0.45) & (r < 0.55)
        if np.any(mid_band):
            O_mid = O[mid_band]; theta_mid = theta[mid_band]
            order = np.argsort(theta_mid)
            theta_sorted = theta_mid[order]; O_sorted = O_mid[order]
            # Count zero crossings around the ring
            signs = np.sign(O_sorted)
            crossings = np.sum(np.abs(np.diff(signs)) > 0)
            angular_m = crossings // 2  # 2 crossings per period
        else:
            angular_m = None
        summary.append({
            "Z": d["Z"], "symbol": d["sym"],
            "cipher_modes": d["cipher_modes"],
            "n_cipher_modes": len(d["cipher_modes"]),
            "mid_radius_angular_zero_crossings": int(crossings) if angular_m is not None else None,
            "estimated_dominant_angular_m": int(angular_m) if angular_m is not None else None,
        })
        print(f"  Z={d['Z']:3d} {d['sym']:>2s}: cipher catalog m_u={sorted({m[0] for m in d['cipher_modes']})}, "
              f"observed dominant m at r=0.5 = {angular_m}")

    (GALLERY_DIR / "gallery_summary.json").write_text(json.dumps({
        "pilot": "engine1_chladni_O_x_gallery",
        "date_run": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "config": {"n_sides": N_SIDES, "n_radial": N_RADIAL,
                    "boundary_resolution": BOUNDARY_RESOLUTION,
                    "n_modes_solved": N_MODES_TO_SOLVE,
                    "node_threshold_frac": NODE_THRESHOLD},
        "elements": summary,
    }, indent=2))
    print(f"\n[done] gallery + summary at: {GALLERY_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
