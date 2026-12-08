#!/usr/bin/env python3
"""
engine1_chladni_O_x_groups_118.py — group all 118 elements by cipher catalog
identity, render the unique O(x) signatures, look for grouping patterns.

Key insight: Au and U share an identical (m_u, m_v) catalog, so they produce
identical O(x) signatures. This script asks the broader question:
  - How many UNIQUE cipher catalogs exist across all 118 elements?
  - Which elements share each catalog?
  - Where do the catalog TRANSITIONS happen (which Z values)?
  - Does the grouping align with period × block structure?
  - Is there an octave-like stepping (frequency equivalence) pattern?

Solve plate ONCE at n_radial=256 for sharp visualization. For each unique
catalog (signature group), compute O(x) once and render. Tag each
signature with the list of elements that produce it.

Output:
  - engine1_chladni_O_x_groups_118/gallery_unique_signatures.png
  - engine1_chladni_O_x_groups_118/per_group_<N>_<catalog>.png
  - engine1_chladni_O_x_groups_118/groups_summary.json
  - engine1_chladni_O_x_groups_118/transitions_report.md

Discipline: equal-amplitude weighting is ONE reading; cipher allows multiple.
This run isolates the catalog-identity question independent of weighting choice.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.patches import Polygon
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

N_SIDES = 24
N_RADIAL = 256
BOUNDARY_RESOLUTION = 64
N_MODES_TO_SOLVE = 160
EIGENVALUE_DEGENERACY_TOL = 1e-3
NODE_THRESHOLD = 0.05

SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")
OUT_DIR = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/engine1_chladni_O_x_groups_118")


def solve_plate():
    print(f"[plate] building {N_SIDES}-gon mesh, n_radial={N_RADIAL}")
    t0 = time.time()
    pts, tris, bdry_mask = build_ngon_mesh(R=1.0, n_radial=N_RADIAL, n_sides=N_SIDES,
                                            boundary_resolution=BOUNDARY_RESOLUTION)
    print(f"[plate] nodes={len(pts)}, tris={len(tris)}, mesh build {time.time()-t0:.1f}s")
    t0 = time.time()
    K, M = assemble_membrane_matrices(pts, tris)
    Kr, Mr, idx_int = apply_dirichlet_bc(K, M, bdry_mask)
    print(f"[plate] interior dofs={len(idx_int)}, assembly {time.time()-t0:.1f}s")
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

    print(f"[classify] expanding + Fourier-analyzing {n_modes} modes...")
    t0 = time.time()
    expanded = []
    m_dominants = []
    for k in range(n_modes):
        u_full = expand_full_field(vecs[:, k], idx_int, len(pts))
        spec = angular_fourier_spectrum(u_full, pts, max_m=20)
        expanded.append(u_full)
        m_dominants.append(int(spec["m_dominant"]))
    print(f"[classify] expansion done {time.time()-t0:.1f}s")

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
    n_pairs = sum(1 for p in paired if np.any(p["sin_vec"]))
    n_single = sum(1 for p in paired if not np.any(p["sin_vec"]))
    print(f"[classify] {n_pairs} chiral pairs + {n_single} unpaired")
    return paired


def find_pair(paired, m_u, m_v):
    target_n = 1 if m_v == 0 else (2 if m_v == 2 else m_v + 1)
    for p in paired:
        if p["m_u"] == m_u and p["n_radial_rank"] == target_n: return p
    return None


def load_all_catalogs():
    """Return {Z: (sorted tuple of (m_u, m_v) pairs)} for all 118 elements."""
    with SIG_JSON.open() as f:
        d = json.load(f)
    out = {}
    meta = {}
    for elem in d["elements"]:
        Z = int(elem["Z"])
        catalog = tuple(sorted({(m["m_u"], m["m_v"]) for m in elem["modes"]}))
        out[Z] = catalog
        meta[Z] = {"symbol": elem["symbol"], "name": elem.get("name", elem["symbol"]),
                    "period": elem["period"], "block": elem["block"], "n_shells": elem["n_shells"]}
    return out, meta


def compute_O_x(plate, paired, catalog):
    pts = plate["pts"]
    L_total = np.zeros(len(pts), dtype=complex)
    R_total = np.zeros(len(pts), dtype=complex)
    missing = []
    for (m_u, m_v) in catalog:
        p = find_pair(paired, m_u, m_v)
        if p is None:
            missing.append((m_u, m_v))
            continue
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
    return O, missing


def analytic_dominant_m_at_radius(plate, O, r_target=0.5, n_theta=512):
    """Bilinear-interp O onto a circle at r=r_target, FFT, return dominant m."""
    pts = plate["pts"]
    # Sample on a regular angular grid
    thetas = np.linspace(0, 2*math.pi, n_theta, endpoint=False)
    xs = r_target * np.cos(thetas)
    ys = r_target * np.sin(thetas)
    # Nearest-neighbor for simplicity (mesh is fine at n_radial=256)
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    _, idx = tree.query(np.column_stack([xs, ys]), k=1)
    O_ring = O[idx]
    # FFT
    Fk = np.fft.fft(O_ring)
    power = np.abs(Fk[:n_theta // 2])**2
    power[0] = 0  # ignore DC
    m_dom = int(np.argmax(power))
    return m_dom, power


def render_signature(plate, O, catalog, Z_list, meta, out_path, idx, total):
    pts = plate["pts"]; tris = plate["tris"]
    triang = Triangulation(pts[:, 0], pts[:, 1], tris)

    # Format Z-list compactly
    if len(Z_list) > 12:
        symbols_str = ", ".join(f"{z}{meta[z]['symbol']}" for z in Z_list[:6]) \
                       + " ... " + ", ".join(f"{z}{meta[z]['symbol']}" for z in Z_list[-3:])
    else:
        symbols_str = ", ".join(f"{z}{meta[z]['symbol']}" for z in Z_list)

    m_u_set = sorted({m[0] for m in catalog})
    m_v_set = sorted({m[1] for m in catalog})
    m_dom, _ = analytic_dominant_m_at_radius(plate, O, r_target=0.5)

    fig = plt.figure(figsize=(14, 5), facecolor="white")
    fig.suptitle(
        f"Group {idx}/{total} — cipher catalog m_u∈{m_u_set}, m_v∈{m_v_set} ({len(catalog)} modes)  "
        f"|  shared by {len(Z_list)} elements: {symbols_str}  "
        f"|  observed dominant m at r=0.5 (FFT) = {m_dom}",
        fontsize=11, fontweight="bold")

    ax = fig.add_subplot(1, 3, 1)
    ax.tripcolor(triang, O, shading="gouraud", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.tricontour(triang, O, levels=[0.0], colors=["white"], linewidths=0.5)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("continuous O(x) field", fontsize=10)

    ax = fig.add_subplot(1, 3, 2)
    sand = np.where(np.abs(O) < NODE_THRESHOLD, 1.0, 0.0)
    ax.tripcolor(triang, sand, shading="flat", cmap="Greys_r", vmin=0.0, vmax=1.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"binary sand pattern (|O| < {int(NODE_THRESHOLD*100)}% peak)",
                  fontsize=10)

    ax = fig.add_subplot(1, 3, 3)
    ax.set_facecolor("white")
    ax.tricontour(triang, O, levels=[0.0], colors=["black"], linewidths=0.8)
    angles = np.linspace(0, 2*math.pi, N_SIDES + 1)
    outline = np.column_stack([np.cos(angles), np.sin(angles)])
    ax.add_patch(Polygon(outline, fill=False, edgecolor="grey", linewidth=0.5))
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("nodal-line contour (zeros of O(x))", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def render_overview_grid(groups_sorted, plate, paired, meta, out_path):
    """Render all unique signatures as a single grid."""
    pts = plate["pts"]; tris = plate["tris"]
    triang = Triangulation(pts[:, 0], pts[:, 1], tris)
    n_groups = len(groups_sorted)
    cols = min(n_groups, 6)
    rows = math.ceil(n_groups / cols)
    fig = plt.figure(figsize=(3.0 * cols, 3.5 * rows + 0.5), facecolor="white")
    fig.suptitle(
        f"Cipher O(x) signature groups — all 118 elements clustered by catalog identity\n"
        f"({n_groups} unique signatures, equal-amplitude weighting, n_radial={N_RADIAL})",
        fontsize=12, fontweight="bold")

    for i, (catalog, Z_list) in enumerate(groups_sorted):
        O, _ = compute_O_x(plate, paired, list(catalog))
        ax = fig.add_subplot(rows, cols, i + 1)
        sand = np.where(np.abs(O) < NODE_THRESHOLD, 1.0, 0.0)
        ax.tripcolor(triang, sand, shading="flat", cmap="Greys_r", vmin=0.0, vmax=1.0)
        m_u_set = sorted({m[0] for m in catalog})
        Z_first = Z_list[0]; Z_last = Z_list[-1]
        if len(Z_list) == 1:
            range_str = f"Z={Z_first} ({meta[Z_first]['symbol']})"
        elif len(Z_list) <= 4:
            range_str = ", ".join(meta[z]['symbol'] for z in Z_list)
        else:
            range_str = f"{meta[Z_first]['symbol']}…{meta[Z_last]['symbol']} ({len(Z_list)} el)"
        ax.set_title(f"m_u∈{m_u_set}\n{range_str}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def find_transitions(catalogs, meta):
    """Find Z values where the cipher catalog changes."""
    transitions = []
    for Z in range(2, 119):
        if catalogs[Z] != catalogs[Z-1]:
            transitions.append({
                "Z": Z, "symbol": meta[Z]["symbol"],
                "period": meta[Z]["period"], "block": meta[Z]["block"],
                "prev_symbol": meta[Z-1]["symbol"],
                "prev_period": meta[Z-1]["period"], "prev_block": meta[Z-1]["block"],
                "catalog_grew_by": sorted(set(catalogs[Z]) - set(catalogs[Z-1])),
                "catalog_lost": sorted(set(catalogs[Z-1]) - set(catalogs[Z])),
            })
    return transitions


def write_transitions_report(transitions, groups_sorted, meta, out_path):
    lines = [
        "# Cipher catalog transitions across the periodic table",
        "",
        "## Catalog growth events (Z where (m_u, m_v) set changes)",
        "",
        "| Z | Symbol | Period | Block | Prev | Grew by | Lost |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in transitions:
        grew = ", ".join(f"({m[0]},{m[1]})" for m in t["catalog_grew_by"]) or "—"
        lost = ", ".join(f"({m[0]},{m[1]})" for m in t["catalog_lost"]) or "—"
        lines.append(
            f"| {t['Z']} | {t['symbol']} | {t['period']} | {t['block']} | "
            f"{t['prev_symbol']} (P{t['prev_period']}/{t['prev_block']}) | {grew} | {lost} |"
        )
    lines.extend(["", "## Signature groups (Z-list per unique catalog)", ""])
    for i, (catalog, Z_list) in enumerate(groups_sorted):
        m_u_set = sorted({m[0] for m in catalog})
        m_v_set = sorted({m[1] for m in catalog})
        symbols = " ".join(f"{z}{meta[z]['symbol']}" for z in Z_list)
        lines.append(f"### Group {i+1}: catalog m_u∈{m_u_set}, m_v∈{m_v_set} ({len(catalog)} modes)")
        lines.append(f"  Z range: {Z_list[0]}–{Z_list[-1]}, {len(Z_list)} elements")
        lines.append(f"  Periods: {sorted({meta[z]['period'] for z in Z_list})}")
        lines.append(f"  Blocks: {sorted({meta[z]['block'] for z in Z_list})}")
        lines.append(f"  Elements: {symbols}")
        lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    print(f"=== Engine 1 Chladni O(x) cipher-catalog grouping across 118 elements ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plate = solve_plate()
    paired = classify_with_chiral_pairing(plate)

    catalogs, meta = load_all_catalogs()
    print(f"[catalogs] loaded {len(catalogs)} element catalogs")

    # Group elements by catalog identity
    groups = defaultdict(list)
    for Z, cat in catalogs.items():
        groups[cat].append(Z)
    for cat in groups: groups[cat].sort()
    # Sort groups by smallest Z in the group (so catalog growth order is preserved)
    groups_sorted = sorted(groups.items(), key=lambda kv: min(kv[1]))
    n_groups = len(groups_sorted)
    print(f"[groups] {n_groups} unique catalogs across 118 elements")
    for i, (cat, zs) in enumerate(groups_sorted):
        m_u = sorted({m[0] for m in cat})
        print(f"  Group {i+1:2d}: m_u={m_u}, {len(zs):3d} elements, Z range {zs[0]:3d}–{zs[-1]:3d}")

    # Render each unique signature individually
    print(f"\n[render] per-group signatures...")
    for i, (cat, zs) in enumerate(groups_sorted):
        O, missing = compute_O_x(plate, paired, list(cat))
        m_u = sorted({m[0] for m in cat})
        png = OUT_DIR / f"group_{i+1:02d}_mu{'-'.join(str(m) for m in m_u)}.png"
        render_signature(plate, O, list(cat), zs, meta, png, idx=i+1, total=n_groups)
        m_dom, _ = analytic_dominant_m_at_radius(plate, O)
        print(f"  Group {i+1}: m_u={m_u} → dominant m at r=0.5 = {m_dom} → {png.name}")

    # Overview grid
    print(f"\n[render] overview grid...")
    overview_png = OUT_DIR / "gallery_unique_signatures.png"
    render_overview_grid(groups_sorted, plate, paired, meta, overview_png)
    print(f"  -> {overview_png}")

    # Transitions report
    transitions = find_transitions(catalogs, meta)
    print(f"\n[transitions] {len(transitions)} catalog-change events:")
    for t in transitions:
        grew = ", ".join(f"({m[0]},{m[1]})" for m in t["catalog_grew_by"]) or "—"
        lost = ", ".join(f"({m[0]},{m[1]})" for m in t["catalog_lost"]) or "—"
        print(f"  Z={t['Z']:3d} {t['symbol']:>3s} (P{t['period']}/{t['block']}): grew by {grew}, lost {lost}")

    report_md = OUT_DIR / "transitions_report.md"
    write_transitions_report(transitions, groups_sorted, meta, report_md)
    print(f"  report -> {report_md}")

    # Machine-readable summary
    summary = {
        "pilot": "engine1_chladni_O_x_groups_118",
        "date_run": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "config": {"n_sides": N_SIDES, "n_radial": N_RADIAL,
                    "boundary_resolution": BOUNDARY_RESOLUTION,
                    "n_modes_solved": N_MODES_TO_SOLVE,
                    "node_threshold_frac": NODE_THRESHOLD},
        "n_elements_total": 118,
        "n_unique_catalogs": n_groups,
        "groups": [
            {
                "group_idx": i+1,
                "catalog": list(list(p) for p in cat),
                "m_u_set": sorted({m[0] for m in cat}),
                "m_v_set": sorted({m[1] for m in cat}),
                "n_modes_in_catalog": len(cat),
                "Z_list": zs,
                "n_elements": len(zs),
                "Z_min": zs[0], "Z_max": zs[-1],
                "periods": sorted({meta[z]['period'] for z in zs}),
                "blocks": sorted({meta[z]['block'] for z in zs}),
            }
            for i, (cat, zs) in enumerate(groups_sorted)
        ],
        "transitions": transitions,
    }
    (OUT_DIR / "groups_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[done] outputs at: {OUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
