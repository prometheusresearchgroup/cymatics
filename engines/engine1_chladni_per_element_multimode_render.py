#!/usr/bin/env python3
"""
engine1_chladni_per_element_multimode_render.py — multi-mode Chladni rendering.

For each element, excite the FULL cipher (m_u, m_v) catalog as a simultaneous
mode superposition (not single-eigenmode), then render:

  Panel 1: snapshot w_super(x,y) = Σ v_k(x,y) — what the plate looks like at one instant
           when all cipher modes are excited with equal amplitude.

  Panel 2: time-averaged intensity ⟨|w|²⟩_t = Σ |v_k(x,y)|²
           — for incommensurate frequencies, cross-terms average to zero.
           Bright = high intensity = sand bounces off here.

  Panel 3: COMMON NODE structure — points where ALL cipher modes have small
           amplitude simultaneously. This is the closest analog to the
           classical Chladni sand-settling pattern (where sand accumulates
           at the persistent zeros of the superposition).
           Bright = persistent node (sand settles) = small Σ |v_k|².

The cipher v13 prediction (K-way primacy thread §3.4) is that cymatics
crystallizes the multi-resolution internal-topology dynamic. Mode
superposition is the rendering that should expose the classical Chladni
"sharp geometric" look the user described.

Output: <element>/engine1_chladni_multimode/multimode_<element>.png +
        per-element + cluster pilot_summary.json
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
N_RADIAL = 32
BOUNDARY_RESOLUTION = 16
N_MODES_TO_SOLVE = 80
SEED = 42

SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")
ELEMENTS_ROOT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/elements")
PILOT_AGG = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/engine1_chladni_pilot_5elem_multimode")


def solve_plate():
    print(f"[plate] building {N_SIDES}-gon mesh, n_radial={N_RADIAL}")
    pts, tris, bdry_mask = build_ngon_mesh(R=1.0, n_radial=N_RADIAL, n_sides=N_SIDES,
                                            boundary_resolution=BOUNDARY_RESOLUTION)
    K, M = assemble_membrane_matrices(pts, tris)
    Kr, Mr, idx_int = apply_dirichlet_bc(K, M, bdry_mask)
    print(f"[plate] interior dofs={len(idx_int)}, solving eigsh k={N_MODES_TO_SOLVE}...")
    M_inv = diags(1.0 / np.array(Mr.sum(axis=1)).flatten())
    M_lump = diags(np.array(Mr.sum(axis=1)).flatten())
    B = (Kr @ M_inv @ Kr).tocsr()
    t0 = time.time()
    vals, vecs = eigsh(B, k=N_MODES_TO_SOLVE, M=M_lump.tocsr(), sigma=0.0, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    print(f"[plate] solved {len(vals)} modes in {time.time()-t0:.1f}s")
    return {"pts": pts, "tris": tris, "idx_int": idx_int, "vals": vals, "vecs": vecs}


def classify_modes(plate):
    pts = plate["pts"]
    idx_int = plate["idx_int"]
    vecs = plate["vecs"]
    n_modes = vecs.shape[1]
    full_vectors = []
    info = []
    m_count = {}
    for k in range(n_modes):
        u_full = expand_full_field(vecs[:, k], idx_int, len(pts))
        spec = angular_fourier_spectrum(u_full, pts, max_m=16)
        m_dom = int(spec["m_dominant"])
        if m_dom == 0:
            m_count[m_dom] = m_count.get(m_dom, 0) + 1
            n_rad = m_count[m_dom]
        else:
            m_count[m_dom] = m_count.get(m_dom, 0) + 1
            n_rad = (m_count[m_dom] + 1) // 2  # 1,1,2,2,3,3,...
        info.append({"idx": k, "m_dominant": m_dom, "n_radial_rank": n_rad,
                     "eigenvalue": float(plate["vals"][k])})
        full_vectors.append(u_full)
    return info, full_vectors


def find_mode_idx(info, m_u, m_v):
    target_n = 1 if m_v == 0 else (2 if m_v == 2 else m_v + 1)
    for mi in info:
        if mi["m_dominant"] == m_u and mi["n_radial_rank"] == target_n:
            return mi["idx"]
    return None


def load_cipher_modes(Z):
    with SIG_JSON.open() as f:
        d = json.load(f)
    for elem in d["elements"]:
        if elem["Z"] == Z:
            return sorted({(m["m_u"], m["m_v"]) for m in elem["modes"]})
    return []


def render_multimode(Z, symbol, plate, info, full_vectors, cipher_modes, out_path):
    pts = plate["pts"]
    tris = plate["tris"]

    # Build per-mode normalized eigenvectors for the cipher catalog
    mode_vectors = []
    missing = []
    for (m_u, m_v) in cipher_modes:
        idx = find_mode_idx(info, m_u, m_v)
        if idx is None:
            missing.append((m_u, m_v))
            continue
        v = full_vectors[idx]
        # Normalize each mode to unit max amplitude (so each contributes equally)
        if np.max(np.abs(v)) > 0:
            v = v / np.max(np.abs(v))
        mode_vectors.append(v)

    if not mode_vectors:
        return None

    # Panel 1: snapshot superposition (all phases = 0, equal amplitudes)
    w_super = np.sum(mode_vectors, axis=0)
    if np.max(np.abs(w_super)) > 0:
        w_super_norm = w_super / np.max(np.abs(w_super))
    else:
        w_super_norm = w_super

    # Panel 2: time-averaged intensity ⟨|w|²⟩ = Σ |v_k|² (incommensurate freqs)
    intensity = np.sum([v**2 for v in mode_vectors], axis=0)
    intensity_norm = intensity / np.max(intensity) if np.max(intensity) > 0 else intensity

    # Panel 3: common-node structure — where intensity is small (where sand settles)
    # Use 1 - intensity_norm so bright = common nodes (sand pattern)
    sand = 1.0 - intensity_norm
    # Threshold: emphasize regions where intensity < 5% of peak (true common nodes)
    sand_strong = np.where(intensity_norm < 0.05, 1.0, 0.0)

    triang = Triangulation(pts[:, 0], pts[:, 1], tris)

    fig = plt.figure(figsize=(16, 5.5), facecolor="white")
    fig.suptitle(
        f"Z={Z} {symbol} — multi-mode Chladni: cipher catalog "
        f"{cipher_modes} excited simultaneously"
        + (f"  (missing: {missing})" if missing else ""),
        fontsize=12, fontweight="bold")

    ax = fig.add_subplot(1, 3, 1)
    ax.tripcolor(triang, w_super_norm, shading="gouraud", cmap="RdBu_r",
                  vmin=-1.0, vmax=1.0)
    ax.tricontour(triang, w_super_norm, levels=[0.0], colors=["white"], linewidths=0.7)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Snapshot w_super(x,y) — instant superposition\n(white lines = instantaneous nodes)",
                  fontsize=10)

    ax = fig.add_subplot(1, 3, 2)
    ax.tripcolor(triang, intensity_norm, shading="gouraud", cmap="inferno",
                  vmin=0.0, vmax=1.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Time-averaged ⟨|w|²⟩ = Σ|v_k|²\nbright = persistent oscillation (sand bounces off)",
                  fontsize=10)

    ax = fig.add_subplot(1, 3, 3)
    ax.tripcolor(triang, sand_strong, shading="flat", cmap="Greys_r",
                  vmin=0.0, vmax=1.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Common-node sand pattern\n(intensity < 5% peak = sand settles, white)",
                  fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_cipher_modes": len(cipher_modes),
        "n_modes_used": len(mode_vectors),
        "n_missing": len(missing),
        "missing": missing,
        "common_node_area_frac": float(np.mean(intensity_norm < 0.05)),
    }


def main():
    print(f"=== Engine 1 Chladni multi-mode rendering ===")
    print(f"Elements: {[s for _, s in ELEMENTS]}")
    plate = solve_plate()
    print(f"[classify] computing m_dominant + radial-rank...")
    info, full_vectors = classify_modes(plate)

    PILOT_AGG.mkdir(parents=True, exist_ok=True)
    element_summaries = []
    for Z, sym in ELEMENTS:
        folder = ELEMENTS_ROOT / f"{Z:03d}_{sym}" / "engine1_chladni_multimode"
        folder.mkdir(parents=True, exist_ok=True)
        cipher_modes = load_cipher_modes(Z)
        png = folder / f"multimode_{Z:03d}_{sym}.png"
        result = render_multimode(Z, sym, plate, info, full_vectors, cipher_modes, png)
        if result is None:
            print(f"  Z={Z} {sym}: NO MODES")
            continue
        result["Z"] = Z; result["symbol"] = sym; result["cipher_modes"] = cipher_modes
        result["png"] = str(png)
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
        element_summaries.append(result)
        print(f"  Z={Z:3d} {sym:>2s}: {len(cipher_modes)} cipher modes, "
              f"common-node area = {result['common_node_area_frac']*100:.1f}% → {png.name}")

    (PILOT_AGG / "pilot_summary.json").write_text(json.dumps({
        "pilot": "engine1_chladni_multimode",
        "date_run": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "config": {"n_sides": N_SIDES, "n_radial": N_RADIAL,
                   "boundary_resolution": BOUNDARY_RESOLUTION,
                   "n_modes_solved": N_MODES_TO_SOLVE},
        "elements": element_summaries,
    }, indent=2))
    print(f"\n[done] outputs:")
    print(f"  Per-element: {ELEMENTS_ROOT}/<NNN>_<sym>/engine1_chladni_multimode/")
    print(f"  Pilot agg:   {PILOT_AGG}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
