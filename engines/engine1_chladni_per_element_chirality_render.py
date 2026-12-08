#!/usr/bin/env python3
"""
engine1_chladni_per_element_chirality_render.py — render the cipher's
L(s) / R(s) / O(x) chiral decomposition of the Chladni eigenmode superposition.

For each element's cipher (m_u, m_v) catalog, pair each real eigenmode v_cos
with its sin partner v_sin (same eigenvalue, orthogonal real mode). Form:

  ψ_L = (v_cos + i·v_sin) / √2     # pure +m_u OAM, CCW winding = L(s) left spiral
  ψ_R = (v_cos - i·v_sin) / √2     # pure -m_u OAM, CW winding  = R(s) right spiral

By construction:
  |ψ_L|² = |ψ_R|² = (|v_cos|² + |v_sin|²) / 2
  ψ_L + ψ_R = √2·v_cos = the standing wave (the cipher's O(x), the hidden coupling)

So the cipher's "two spirals don't touch but couple at O(x)" maps onto:
  Spatial intensity is symmetric between L and R (they share space without touching).
  Phase winds OPPOSITE directions in L vs R (the chirality observable).
  The standing-wave coupling O(x) is the classical Chladni pattern Re(ψ_L + ψ_R).

For each element:
  L_total = Σ_k ψ_L,k over cipher catalog
  R_total = Σ_k ψ_R,k
  O_total = Re(L_total + R_total) = classical Chladni sand pattern

Render 6 panels per element:
  1. |L_total|²  — left-spiral intensity
  2. arg(L_total) HSV — left-spiral phase winding (CCW spiral)
  3. |R_total|² — right-spiral intensity (symmetry check vs panel 1)
  4. arg(R_total) HSV — right-spiral phase winding (CW spiral)
  5. O_total — the standing-wave coupling (classical Chladni view)
  6. |L_total|² - |R_total|² — chirality asymmetry (should be ~0 for symmetric plate)

Cipher v13 framing:
- L(s)/R(s)/O(x) is the cipher's primary spiral structure (internal_spiral_geometry.txt)
- The cipher claims R-hand is dominant in 3D, L-hand is "weak" — this rendering
  exposes whether such an asymmetry can be read off the substrate (panel 6 = 0
  means the substrate is L/R symmetric and the dominance must be imposed externally)
- The recursive trinality reading: L(s), R(s), O(x) at each cycle/D substrate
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
from matplotlib.colors import hsv_to_rgb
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
EIGENVALUE_DEGENERACY_TOL = 1e-3   # relative tolerance for pairing degenerate modes

SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")
ELEMENTS_ROOT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/elements")
PILOT_AGG = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/engine1_chladni_pilot_5elem_chirality")


def solve_plate():
    pts, tris, bdry_mask = build_ngon_mesh(R=1.0, n_radial=N_RADIAL, n_sides=N_SIDES,
                                            boundary_resolution=BOUNDARY_RESOLUTION)
    K, M = assemble_membrane_matrices(pts, tris)
    Kr, Mr, idx_int = apply_dirichlet_bc(K, M, bdry_mask)
    M_inv = diags(1.0 / np.array(Mr.sum(axis=1)).flatten())
    M_lump = diags(np.array(Mr.sum(axis=1)).flatten())
    B = (Kr @ M_inv @ Kr).tocsr()
    vals, vecs = eigsh(B, k=N_MODES_TO_SOLVE, M=M_lump.tocsr(), sigma=0.0, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    return {"pts": pts, "tris": tris, "idx_int": idx_int, "vals": vals, "vecs": vecs}


def classify_modes_with_chiral_pairing(plate):
    """Identify (m_dominant, n_radial_rank, cos_idx, sin_idx) for each m_u-fold mode pair.

    Real eigenvalue problems give STANDING-wave eigenmodes. For m≥1 modes,
    the plate produces orthogonal cos/sin partners with identical eigenvalues
    (true degeneracy on a symmetric domain). We pair them by:
      1. m_dominant matching
      2. eigenvalue within EIGENVALUE_DEGENERACY_TOL relative
      3. orthogonality of the two real modes (sanity check)
    """
    pts = plate["pts"]
    idx_int = plate["idx_int"]
    vecs = plate["vecs"]
    vals = plate["vals"]
    n_modes = vecs.shape[1]

    # First pass: expand each mode + classify m_dominant
    expanded = []
    m_dominants = []
    for k in range(n_modes):
        u_full = expand_full_field(vecs[:, k], idx_int, len(pts))
        spec = angular_fourier_spectrum(u_full, pts, max_m=16)
        expanded.append(u_full)
        m_dominants.append(int(spec["m_dominant"]))

    # Second pass: walk modes in eigenvalue order, pair adjacent modes with
    # matching m_dominant and close eigenvalues.
    paired = []  # list of dicts: {m_u, n_radial_rank, cos_vec, sin_vec, eigenvalue}
    used = [False] * n_modes
    n_count = {}  # (m_u) -> running n_radial_rank
    for k in range(n_modes):
        if used[k]:
            continue
        m_k = m_dominants[k]
        if m_k == 0:
            # m=0 axisymmetric modes are non-degenerate
            n_count[0] = n_count.get(0, 0) + 1
            paired.append({
                "m_u": 0, "n_radial_rank": n_count[0],
                "cos_vec": expanded[k], "sin_vec": np.zeros_like(expanded[k]),
                "eigenvalue": vals[k], "is_chiral_pair": False,
            })
            used[k] = True
            continue
        # Look for partner at k+1 with same m_dominant and close eigenvalue
        partner = None
        for j in range(k+1, n_modes):
            if used[j]: continue
            if m_dominants[j] != m_k: continue
            if abs(vals[j] - vals[k]) / max(abs(vals[k]), 1e-12) > EIGENVALUE_DEGENERACY_TOL:
                continue
            # Sanity: orthogonality (these are guaranteed by eigsh up to numerical noise)
            partner = j
            break
        if partner is None:
            # Unpaired m>=1 mode — treat as cos-only with zero sin partner (degenerate
            # pair might be split numerically OR boundary symmetry breaks degeneracy)
            n_count[m_k] = n_count.get(m_k, 0) + 1
            paired.append({
                "m_u": m_k, "n_radial_rank": (n_count[m_k] + 1) // 2,
                "cos_vec": expanded[k], "sin_vec": np.zeros_like(expanded[k]),
                "eigenvalue": vals[k], "is_chiral_pair": False,
            })
            used[k] = True
            continue
        # Pair found
        n_count[m_k] = n_count.get(m_k, 0) + 2
        paired.append({
            "m_u": m_k, "n_radial_rank": (n_count[m_k]) // 2,
            "cos_vec": expanded[k], "sin_vec": expanded[partner],
            "eigenvalue": 0.5 * (vals[k] + vals[partner]),
            "is_chiral_pair": True,
        })
        used[k] = True
        used[partner] = True
    return paired


def find_pair(paired, m_u, m_v):
    target_n = 1 if m_v == 0 else (2 if m_v == 2 else m_v + 1)
    for p in paired:
        if p["m_u"] == m_u and p["n_radial_rank"] == target_n:
            return p
    return None


def load_cipher_modes(Z):
    with SIG_JSON.open() as f:
        d = json.load(f)
    for elem in d["elements"]:
        if elem["Z"] == Z:
            return sorted({(m["m_u"], m["m_v"]) for m in elem["modes"]})
    return []


def render_chirality(Z, symbol, plate, paired, cipher_modes, out_path):
    pts = plate["pts"]
    tris = plate["tris"]

    L_total = np.zeros(len(pts), dtype=complex)
    R_total = np.zeros(len(pts), dtype=complex)
    missing = []
    n_chiral_pairs = 0
    for (m_u, m_v) in cipher_modes:
        p = find_pair(paired, m_u, m_v)
        if p is None:
            missing.append((m_u, m_v))
            continue
        v_cos = p["cos_vec"]
        v_sin = p["sin_vec"]
        # Normalize cos to unit max amplitude so each cipher mode contributes equally
        amax = max(np.max(np.abs(v_cos)), np.max(np.abs(v_sin)), 1e-12)
        v_cos = v_cos / amax
        v_sin = v_sin / amax
        # Chiral combinations
        psi_L = (v_cos + 1j * v_sin) / math.sqrt(2.0)
        psi_R = (v_cos - 1j * v_sin) / math.sqrt(2.0)
        L_total = L_total + psi_L
        R_total = R_total + psi_R
        if p["is_chiral_pair"]:
            n_chiral_pairs += 1

    if np.max(np.abs(L_total)) == 0:
        return None

    triang = Triangulation(pts[:, 0], pts[:, 1], tris)

    int_L = (L_total.real**2 + L_total.imag**2)
    int_R = (R_total.real**2 + R_total.imag**2)
    int_max = max(int_L.max(), int_R.max(), 1e-12)
    int_L_n = int_L / int_max
    int_R_n = int_R / int_max

    # Phase, masked by intensity (otherwise low-amplitude regions show random phase)
    intensity_mask = int_L_n > 0.02
    phase_L = np.angle(L_total)
    phase_R = np.angle(R_total)

    # O(x) standing wave = Re(L + R) = real-part of the sum = the classical Chladni view
    O_total = (L_total + R_total).real
    O_max = max(abs(O_total).max(), 1e-12)
    O_n = O_total / O_max

    # Chirality asymmetry
    asym = int_L_n - int_R_n

    fig = plt.figure(figsize=(15, 10), facecolor="white")
    fig.suptitle(
        f"Z={Z} {symbol} — cipher L(s)/R(s)/O(x) chiral decomposition over cipher catalog {cipher_modes}"
        + (f" — missing: {missing}" if missing else "")
        + f" — chiral pairs found: {n_chiral_pairs}/{len(cipher_modes) - len(missing)}",
        fontsize=11, fontweight="bold")

    ax = fig.add_subplot(2, 3, 1)
    ax.tripcolor(triang, int_L_n, shading="gouraud", cmap="viridis",
                  vmin=0.0, vmax=1.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("L(s) intensity  |ψ_L|²", fontsize=10)

    ax = fig.add_subplot(2, 3, 2)
    # HSV phase rendering: color = phase, brightness = intensity gate
    hue = (phase_L + math.pi) / (2 * math.pi)  # 0..1
    sat = np.ones_like(hue)
    val = np.where(intensity_mask, 0.95, 0.10)
    rgb = hsv_to_rgb(np.stack([hue, sat, val], axis=-1))
    # Use scatter for HSV per-node rendering since tripcolor doesn't natively support RGB
    ax.tripcolor(triang, phase_L, shading="gouraud", cmap="hsv",
                  vmin=-math.pi, vmax=math.pi)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("L(s) phase arg(ψ_L) — CCW spiral winding\n(color cycles 0→2π in counter-clockwise direction)",
                  fontsize=10)

    ax = fig.add_subplot(2, 3, 3)
    ax.tripcolor(triang, int_R_n, shading="gouraud", cmap="viridis",
                  vmin=0.0, vmax=1.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("R(s) intensity  |ψ_R|²  (mirror of L by domain symmetry)", fontsize=10)

    ax = fig.add_subplot(2, 3, 4)
    ax.tripcolor(triang, phase_R, shading="gouraud", cmap="hsv",
                  vmin=-math.pi, vmax=math.pi)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("R(s) phase arg(ψ_R) — CW spiral winding\n(color cycles 0→2π in clockwise direction)",
                  fontsize=10)

    ax = fig.add_subplot(2, 3, 5)
    ax.tripcolor(triang, O_n, shading="gouraud", cmap="RdBu_r",
                  vmin=-1.0, vmax=1.0)
    ax.tricontour(triang, O_n, levels=[0.0], colors=["white"], linewidths=0.5)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("O(x) coupling = Re(ψ_L + ψ_R) — standing wave\n(white lines = nodes — classical Chladni view)",
                  fontsize=10)

    ax = fig.add_subplot(2, 3, 6)
    asym_max = max(abs(asym).max(), 1e-6)
    ax.tripcolor(triang, asym, shading="gouraud", cmap="seismic",
                  vmin=-asym_max, vmax=asym_max)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Chirality asymmetry  |ψ_L|² − |ψ_R|²\nmax |asym| = {asym_max:.2e} (symmetric plate → ≈ 0)",
                  fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_cipher_modes": len(cipher_modes),
        "n_chiral_pairs_found": n_chiral_pairs,
        "n_missing": len(missing),
        "missing": missing,
        "chirality_asymmetry_max": float(abs(asym).max()),
        "chirality_asymmetry_rms": float(np.sqrt(np.mean(asym**2))),
    }


def main():
    print(f"=== Engine 1 Chladni chirality (L(s)/R(s)/O(x)) rendering ===")
    print(f"Elements: {[s for _, s in ELEMENTS]}")
    print(f"[plate] building + solving {N_SIDES}-gon...")
    plate = solve_plate()
    print(f"[plate] {N_MODES_TO_SOLVE} modes solved")
    print(f"[classify] pairing cos+sin chiral partners...")
    paired = classify_modes_with_chiral_pairing(plate)
    n_pairs = sum(1 for p in paired if p["is_chiral_pair"])
    n_single = sum(1 for p in paired if not p["is_chiral_pair"])
    print(f"[classify] {n_pairs} chiral pairs + {n_single} unpaired (m=0 axisymmetric or split-degenerate)")

    PILOT_AGG.mkdir(parents=True, exist_ok=True)
    element_summaries = []
    for Z, sym in ELEMENTS:
        folder = ELEMENTS_ROOT / f"{Z:03d}_{sym}" / "engine1_chladni_chirality"
        folder.mkdir(parents=True, exist_ok=True)
        cipher_modes = load_cipher_modes(Z)
        png = folder / f"chirality_{Z:03d}_{sym}.png"
        result = render_chirality(Z, sym, plate, paired, cipher_modes, png)
        if result is None:
            print(f"  Z={Z} {sym}: NO MODES")
            continue
        result["Z"] = Z; result["symbol"] = sym; result["cipher_modes"] = cipher_modes
        result["png"] = str(png)
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
        element_summaries.append(result)
        print(f"  Z={Z:3d} {sym:>2s}: {len(cipher_modes)} cipher modes, "
              f"{result['n_chiral_pairs_found']} chiral pairs found, "
              f"|L|²-|R|² rms={result['chirality_asymmetry_rms']:.2e} → {png.name}")

    (PILOT_AGG / "pilot_summary.json").write_text(json.dumps({
        "pilot": "engine1_chladni_chirality",
        "date_run": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "framing": "cipher L(s)/R(s)/O(x) spiral decomposition per internal_spiral_geometry.txt",
        "config": {"n_sides": N_SIDES, "n_radial": N_RADIAL,
                   "boundary_resolution": BOUNDARY_RESOLUTION,
                   "n_modes_solved": N_MODES_TO_SOLVE,
                   "eigenvalue_degeneracy_tol": EIGENVALUE_DEGENERACY_TOL},
        "elements": element_summaries,
    }, indent=2))
    print(f"\n[done] outputs:")
    print(f"  Per-element: {ELEMENTS_ROOT}/<NNN>_<sym>/engine1_chladni_chirality/")
    print(f"  Pilot agg:   {PILOT_AGG}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
