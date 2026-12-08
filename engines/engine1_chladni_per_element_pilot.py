#!/usr/bin/env python3
"""
engine1_chladni_per_element_pilot.py — Engine 1 (Chladni 2D plate) per-element pilot.

Pre-reg: tests/test_engine1_chladni_per_element_5elem_2026-05-26.md

For 5 representative elements (H, C, Fe, Au, U), solve the regular-24-gon
Chladni plate eigenvalue problem ONCE, then for each cipher-predicted (m_u, m_v)
pair (from per_element_signatures.json) locate the plate eigenmode with
matching (m_dominant=m_u, radial-order-rank=m_v) and:
  - render its nodal-pattern PNG
  - run construction-equality null battery
  - record per-mode + per-element verdicts

Outputs:
  Time Ledger Theory/Cipher/v13/analyses/elements/<NNN>_<sym>/engine1_chladni_pilot/
    eigenspectrum.json
    mode_<m>_<n>_nodal.png
    mode_<m>_<n>_summary.json
    element_summary.json
    INDEX.txt

  Time Ledger Theory/Cipher/v13/analyses/engine1_chladni_pilot_5elem/
    pilot_summary.json
    pilot_report.md

Discipline:
  - No drive frequency applied. Pure eigenmode geometry comparison.
  - No cipher geometry fed into initial conditions.
  - Construction-equality null battery on every mode.
  - Renders use displacement field w(x,y), NOT |w|² (avoids the doubling bug).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import eigsh

_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))

from chladni_ngon_fem import (
    build_ngon_mesh,
    assemble_membrane_matrices,
    apply_dirichlet_bc,
    expand_full_field,
    angular_fourier_spectrum,
    find_peak_angles,
    angular_residual,
    regular_ngon_angles,
    fibonacci_spiral_angles,
    classify_mode,
    membrane_eig_to_dimless_freq,
)

# ---------------------------------------------------------------------------
# Config (LOCKED by pre-reg)
# ---------------------------------------------------------------------------

ELEMENTS = [(1, "H"), (6, "C"), (26, "Fe"), (79, "Au"), (92, "U")]
# Defaults — overridable via CLI
DEFAULT_N_SIDES = 24               # 24-gon approximates circular plate
DEFAULT_N_RADIAL = 32              # mesh density
DEFAULT_BOUNDARY_RESOLUTION = 16   # A5a proper edge clamping
FORMULATION = "plate_clamped"      # Ciarlet-Raviart mixed biharmonic
ELEMENT_ORDER = "P1"               # P2 falls back for plate_clamped
N_MODES_TO_SOLVE = 80
SEED = 42

# These get set in main() from CLI args, then read by other functions
N_SIDES = DEFAULT_N_SIDES
N_RADIAL = DEFAULT_N_RADIAL
BOUNDARY_RESOLUTION = DEFAULT_BOUNDARY_RESOLUTION
PILOT_TAG = "24gon"  # used in output paths; set from N_SIDES at runtime

VERDICT_NGON_RESIDUAL_PASS_RAD = math.pi / 8     # P2 PASS threshold
VERDICT_NGON_RESIDUAL_PARTIAL_RAD = math.pi / 4  # P2 PARTIAL threshold
VERDICT_NULL_BATTERY_PASS_FRAC = 0.80            # P3 fraction of modes beating all 4 nulls

SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")
ELEMENTS_ROOT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/elements")
# Aggregate output dir is plate-shape-tagged so multiple geometry tests don't collide
PILOT_AGG_BASE = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses")


# ---------------------------------------------------------------------------
# Plate solver — keeps eigenvectors so we can render nodal patterns
# ---------------------------------------------------------------------------

def solve_plate_keep_vectors():
    """Solve the 24-gon clamped plate once; return mesh + eigenvalues + eigenvectors."""
    print(f"[plate] building {N_SIDES}-gon mesh, n_radial={N_RADIAL}, boundary_resolution={BOUNDARY_RESOLUTION}")
    pts, tris, bdry_mask = build_ngon_mesh(
        R=1.0, n_radial=N_RADIAL, n_sides=N_SIDES,
        boundary_resolution=BOUNDARY_RESOLUTION,
    )
    n_nodes = len(pts)
    print(f"[plate] nodes={n_nodes}, tris={len(tris)}, boundary_nodes={int(bdry_mask.sum())}")

    # Assemble membrane stiffness K and mass M
    K, M = assemble_membrane_matrices(pts, tris)

    # Apply Dirichlet BC (clamped edge: w=0 on boundary)
    Kr, Mr, idx_int = apply_dirichlet_bc(K, M, bdry_mask)
    print(f"[plate] interior dofs = {len(idx_int)}")

    # For plate_clamped formulation: build the Ciarlet-Raviart biharmonic = K M^-1 K
    from scipy.sparse import diags
    M_inv = diags(1.0 / np.array(Mr.sum(axis=1)).flatten())
    M_lump = diags(np.array(Mr.sum(axis=1)).flatten())
    B = (Kr @ M_inv @ Kr).tocsr()

    n_solve = min(N_MODES_TO_SOLVE, len(idx_int) - 2)
    print(f"[plate] solving eigsh for k={n_solve} modes (clamped biharmonic)...")
    t0 = time.time()
    vals, vecs = eigsh(B, k=n_solve, M=M_lump.tocsr(), sigma=0.0, which="LM")
    print(f"[plate] eigsh done in {time.time()-t0:.1f}s")

    # Sort by eigenvalue
    order = np.argsort(vals)
    vals = vals[order]
    vecs = vecs[:, order]

    return {
        "pts": pts,
        "tris": tris,
        "bdry_mask": bdry_mask,
        "idx_int": idx_int,
        "vals": vals,
        "vecs": vecs,  # shape (n_interior, n_solve)
    }


def classify_all_modes(plate):
    """For each eigenmode, compute m_dominant, radial-order-rank, peak angles."""
    pts = plate["pts"]
    idx_int = plate["idx_int"]
    n_nodes = len(pts)
    vals = plate["vals"]
    vecs = plate["vecs"]
    n_modes = vecs.shape[1]

    rng = np.random.default_rng(SEED)
    modes_info = []
    m_count = {}  # m_dominant -> running radial rank
    for k in range(n_modes):
        u_full = expand_full_field(vecs[:, k], idx_int, n_nodes)
        spec = angular_fourier_spectrum(u_full, pts, max_m=16)
        cls = classify_mode(spec["spectrum_normalized"], N_SIDES)
        m_dom = int(spec["m_dominant"])
        # Assign radial-rank for this m_dom (1-indexed)
        # Pair modes with m>=1 as doubly-degenerate (cos+sin partners); n_radial advances every 2 occurrences
        if m_dom == 0:
            m_count[m_dom] = m_count.get(m_dom, 0) + 1
            n_rad = m_count[m_dom]
        else:
            # Count occurrences; same (m, n) appears twice (cos and sin); n advances every 2 occurrences
            m_count[m_dom] = m_count.get(m_dom, 0) + 1
            n_rad = (m_count[m_dom] + 1) // 2  # 1, 1, 2, 2, 3, 3, ...
        modes_info.append({
            "idx": k,
            "eigenvalue": float(vals[k]),
            "f_dimless": float(membrane_eig_to_dimless_freq(vals[k])),
            "m_dominant": m_dom,
            "n_radial_rank": int(n_rad),
            "fraction_dominant": float(spec["fraction_dominant"]),
            "fraction_m0": float(spec["fraction_m0"]),
            "u_full": u_full,
        })
    return modes_info


def find_mode_for_cipher(modes_info, m_u, m_v):
    """Find the first eigenmode with m_dominant=m_u and n_radial_rank=m_v.

    Cipher's m_v is in {0, 2} — interpret as 1-indexed radial rank: m_v=0 → n=1, m_v=2 → n=2.
    """
    target_n = 1 if m_v == 0 else (2 if m_v == 2 else m_v + 1)
    for mi in modes_info:
        if mi["m_dominant"] == m_u and mi["n_radial_rank"] == target_n:
            return mi
    return None


# ---------------------------------------------------------------------------
# Null battery
# ---------------------------------------------------------------------------

def compute_null_battery(peaks, m_u, rng):
    """Return dict of residuals against canonical_pts_regular(m_u) and 4 nulls."""
    pred_ngon = regular_ngon_angles(m_u) if m_u >= 1 else np.array([])
    pred_nm1  = regular_ngon_angles(max(m_u - 1, 1)) if m_u >= 1 else np.array([])
    pred_np1  = regular_ngon_angles(m_u + 1)
    pred_fib  = fibonacci_spiral_angles(max(m_u, 1))

    def resid_med(observed, predicted):
        if len(observed) == 0 or len(predicted) == 0:
            return float("nan")
        return angular_residual(observed, predicted)["median_deg"]

    rand_meds = []
    if m_u >= 1:
        for _ in range(50):
            rand = rng.uniform(0.0, 2.0 * math.pi, max(m_u, 1))
            rand_meds.append(angular_residual(peaks, rand)["median_deg"])

    return {
        "cipher_ngon_median_deg":     resid_med(peaks, pred_ngon),
        "nminus1_null_median_deg":    resid_med(peaks, pred_nm1),
        "nplus1_null_median_deg":     resid_med(peaks, pred_np1),
        "fibonacci_null_median_deg":  resid_med(peaks, pred_fib),
        "random_null_median_deg":     float(np.nanmean(rand_meds)) if rand_meds else float("nan"),
    }


def beats_all_nulls(null_battery):
    """True if cipher_ngon residual is strictly less than all 4 nulls."""
    c = null_battery["cipher_ngon_median_deg"]
    if math.isnan(c):
        return False
    nulls = [null_battery[k] for k in ("nminus1_null_median_deg", "nplus1_null_median_deg",
                                        "fibonacci_null_median_deg", "random_null_median_deg")]
    nulls = [x for x in nulls if not math.isnan(x)]
    return all(c < n for n in nulls)


# ---------------------------------------------------------------------------
# Nodal-pattern render
# ---------------------------------------------------------------------------

def render_nodal_pattern(mode, m_u, m_v, out_path, eigenvalue, f_dimless, Z, symbol):
    """Render the |w(x, y)| field of the eigenmode as a Chladni-style heatmap.

    Renders displacement w (signed), with peaks/anti-peaks visible, AND the
    nodal lines (zeros of w) overlaid in white.
    """
    pts = mode["pts_ref"]
    tris = mode["tris_ref"]
    u = mode["u_full"]
    # Normalize for visualization
    if np.max(np.abs(u)) > 0:
        u = u / np.max(np.abs(u))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="white")
    fig.suptitle(f"Z={Z} {symbol}  —  cipher mode (m_u={m_u}, m_v={m_v})  "
                  f"→  plate eigenmode (m={m_u}, n={1 if m_v==0 else (2 if m_v==2 else m_v+1)})  "
                  f"|  λ={eigenvalue:.4f}, f_dimless={f_dimless:.4f}",
                  fontsize=11, fontweight="bold")
    triang = Triangulation(pts[:, 0], pts[:, 1], tris)

    # Left panel: signed displacement w (Chladni-style heatmap)
    ax = axes[0]
    tpc = ax.tripcolor(triang, u, shading="gouraud",
                        cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.tricontour(triang, u, levels=[0.0], colors=["white"], linewidths=1.0)
    plt.colorbar(tpc, ax=ax, label="w (normalized)")
    ax.set_aspect("equal")
    ax.set_title("displacement w(x,y) — Chladni nodal pattern (white = nodes)")
    ax.set_xticks([]); ax.set_yticks([])

    # Right panel: |w|² intensity (the classical sand-pattern view: sand settles where |w| is small)
    ax = axes[1]
    intensity = np.abs(u)
    tpc2 = ax.tripcolor(triang, intensity, shading="gouraud",
                         cmap="inferno", vmin=0.0, vmax=1.0)
    plt.colorbar(tpc2, ax=ax, label="|w|")
    ax.set_aspect("equal")
    ax.set_title("|w(x,y)| — sand settles in dark regions (nodes)")
    ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-element + cluster driver
# ---------------------------------------------------------------------------

def load_cipher_modes(Z):
    with SIG_JSON.open() as f:
        d = json.load(f)
    for elem in d["elements"]:
        if elem["Z"] == Z:
            distinct = sorted({(m["m_u"], m["m_v"]) for m in elem["modes"]})
            return distinct
    return []


def run_element(Z, symbol, modes_info, plate, rng):
    folder_name = f"{Z:03d}_{symbol}"
    element_dir = ELEMENTS_ROOT / folder_name
    pilot_dir = element_dir / f"engine1_chladni_pilot_{PILOT_TAG}"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    cipher_modes = load_cipher_modes(Z)
    print(f"\n[{Z:3d} {symbol}] cipher_modes ({len(cipher_modes)}): {cipher_modes}")

    per_mode_results = []
    for (m_u, m_v) in cipher_modes:
        mode = find_mode_for_cipher(modes_info, m_u, m_v)
        if mode is None:
            print(f"  ({m_u},{m_v}) → NO MATCHING EIGENMODE FOUND")
            per_mode_results.append({
                "m_u": m_u, "m_v": m_v, "status": "MISSING_MODE",
            })
            continue
        # Attach mesh refs for rendering
        mode["pts_ref"] = plate["pts"]
        mode["tris_ref"] = plate["tris"]

        # Peak detection
        peaks = find_peak_angles(mode["u_full"], plate["pts"], m_u) if m_u >= 1 else np.array([])
        nulls = compute_null_battery(peaks, m_u, rng)
        beats = beats_all_nulls(nulls)
        cipher_ngon_rad = math.radians(nulls.get("cipher_ngon_median_deg", float("nan"))) \
                          if not math.isnan(nulls.get("cipher_ngon_median_deg", float("nan"))) else float("nan")

        # Render
        png_path = pilot_dir / f"mode_m{m_u}_n{m_v}_nodal.png"
        render_nodal_pattern(mode, m_u, m_v, png_path,
                              eigenvalue=mode["eigenvalue"],
                              f_dimless=mode["f_dimless"],
                              Z=Z, symbol=symbol)

        result = {
            "m_u": m_u, "m_v": m_v,
            "status": "OK",
            "plate_eigenmode_idx": mode["idx"],
            "plate_m_dominant": mode["m_dominant"],
            "plate_n_radial_rank": mode["n_radial_rank"],
            "eigenvalue": mode["eigenvalue"],
            "f_dimless": mode["f_dimless"],
            "fraction_dominant": mode["fraction_dominant"],
            "n_peaks_found": len(peaks),
            "peak_angles_deg": [float(math.degrees(a)) for a in peaks],
            "null_battery": nulls,
            "cipher_ngon_residual_rad": cipher_ngon_rad,
            "beats_all_nulls": beats,
            "png_path": str(png_path.relative_to(element_dir)),
        }
        per_mode_results.append(result)
        # Per-mode JSON
        (pilot_dir / f"mode_m{m_u}_n{m_v}_summary.json").write_text(
            json.dumps(result, indent=2))

        verdict_str = "✓" if (not math.isnan(cipher_ngon_rad) and cipher_ngon_rad < VERDICT_NGON_RESIDUAL_PASS_RAD) else \
                      ("~" if (not math.isnan(cipher_ngon_rad) and cipher_ngon_rad < VERDICT_NGON_RESIDUAL_PARTIAL_RAD) else "✗")
        nulls_str = "beats all nulls" if beats else "DOES NOT beat all nulls"
        print(f"  ({m_u},{m_v}) → plate (m={mode['m_dominant']}, n={mode['n_radial_rank']}), "
              f"residual={nulls.get('cipher_ngon_median_deg', float('nan')):.1f}° {verdict_str}, {nulls_str}")

    # Per-element verdict
    ok = [r for r in per_mode_results if r["status"] == "OK"]
    missing = [r for r in per_mode_results if r["status"] == "MISSING_MODE"]
    p1_pass = (len(missing) == 0)
    if ok:
        residuals_rad = [r["cipher_ngon_residual_rad"] for r in ok
                          if not math.isnan(r["cipher_ngon_residual_rad"])]
        mean_residual = float(np.mean(residuals_rad)) if residuals_rad else float("nan")
        p2_pass = mean_residual < VERDICT_NGON_RESIDUAL_PASS_RAD if not math.isnan(mean_residual) else False
        p2_partial = mean_residual < VERDICT_NGON_RESIDUAL_PARTIAL_RAD if not math.isnan(mean_residual) else False
        n_beats = sum(1 for r in ok if r["beats_all_nulls"])
        p3_frac = n_beats / len(ok)
        p3_pass = p3_frac >= VERDICT_NULL_BATTERY_PASS_FRAC
    else:
        mean_residual = float("nan")
        p2_pass = False; p2_partial = False; p3_frac = 0.0; p3_pass = False

    element_summary = {
        "Z": Z, "symbol": symbol,
        "n_cipher_modes": len(cipher_modes),
        "n_modes_ok": len(ok),
        "n_modes_missing": len(missing),
        "mean_ngon_residual_rad": mean_residual,
        "mean_ngon_residual_deg": math.degrees(mean_residual) if not math.isnan(mean_residual) else float("nan"),
        "verdicts": {
            "P1_all_modes_found": p1_pass,
            "P2_residual_pass": p2_pass,
            "P2_residual_partial": p2_partial,
            "P3_null_battery_frac_beating": p3_frac,
            "P3_null_battery_pass": p3_pass,
        },
        "per_mode": per_mode_results,
    }
    (pilot_dir / "element_summary.json").write_text(json.dumps(element_summary, indent=2))

    # INDEX.txt
    (pilot_dir / "INDEX.txt").write_text(
        f"Engine 1 Chladni per-element pilot — {Z} {symbol}\n"
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n"
        f"Pre-reg: tests/test_engine1_chladni_per_element_5elem_2026-05-26.md\n"
        f"Cipher modes: {len(cipher_modes)}, OK: {len(ok)}, Missing: {len(missing)}\n"
        f"P1 (all modes found): {p1_pass}\n"
        f"P2 (mean residual): {math.degrees(mean_residual) if not math.isnan(mean_residual) else 'n/a':.2f}° "
            f"({'PASS' if p2_pass else ('PARTIAL' if p2_partial else 'FAIL')})\n"
        f"P3 (null battery frac beating): {p3_frac*100:.0f}% "
            f"({'PASS' if p3_pass else 'FAIL'})\n"
    )

    return element_summary


def write_pilot_summary(element_summaries):
    pilot_agg_root = PILOT_AGG_BASE / f"engine1_chladni_pilot_5elem_{PILOT_TAG}"
    pilot_agg_root.mkdir(parents=True, exist_ok=True)

    # Cluster verdict logic
    n_elements = len(element_summaries)
    n_p1 = sum(1 for e in element_summaries if e["verdicts"]["P1_all_modes_found"])
    n_p2 = sum(1 for e in element_summaries if e["verdicts"]["P2_residual_pass"])
    n_p3 = sum(1 for e in element_summaries if e["verdicts"]["P3_null_battery_pass"])

    p1_cluster_pass = (n_p1 == n_elements)
    p2_cluster_pass = (n_p2 == n_elements)
    p3_cluster_pass = (n_p3 == n_elements)
    n_pass_categories = sum([p1_cluster_pass, p2_cluster_pass, p3_cluster_pass])
    if n_pass_categories == 3:
        overall = "STRONG_VALIDATION"
    elif n_pass_categories == 2:
        overall = "MODERATE"
    elif n_pass_categories <= 1:
        overall = "HONEST_NEGATIVE"
    else:
        overall = "UNKNOWN"

    pilot_summary = {
        "pilot_id": "ENG1-PE-PILOT-5",
        "date_run": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "pre_reg": "tests/test_engine1_chladni_per_element_5elem_2026-05-26.md",
        "engine": "Engine 1 (Chladni 2D plate) — chladni_ngon_fem.py",
        "config": {
            "n_sides": N_SIDES, "n_radial": N_RADIAL,
            "formulation": FORMULATION, "element_order": ELEMENT_ORDER,
            "n_modes_solved": N_MODES_TO_SOLVE, "seed": SEED,
            "boundary_resolution": BOUNDARY_RESOLUTION,
        },
        "elements": element_summaries,
        "cluster_verdict": {
            "n_elements": n_elements,
            "P1_pass_count": n_p1, "P1_cluster_pass": p1_cluster_pass,
            "P2_pass_count": n_p2, "P2_cluster_pass": p2_cluster_pass,
            "P3_pass_count": n_p3, "P3_cluster_pass": p3_cluster_pass,
            "n_pass_categories": n_pass_categories,
            "overall_verdict": overall,
        },
    }
    (pilot_agg_root / "pilot_summary.json").write_text(json.dumps(pilot_summary, indent=2))

    # Human-readable report
    lines = [
        "# Engine 1 Chladni per-element pilot — cluster report",
        "",
        f"**Pilot ID:** ENG1-PE-PILOT-5",
        f"**Run date:** {pilot_summary['date_run']}",
        f"**Pre-reg:** {pilot_summary['pre_reg']}",
        f"**Engine:** {pilot_summary['engine']}",
        "",
        f"## Cluster verdict — **{overall}**",
        "",
        f"- P1 (all modes found): {n_p1}/{n_elements} elements PASS — cluster {'PASS' if p1_cluster_pass else 'FAIL'}",
        f"- P2 (mean residual < π/8): {n_p2}/{n_elements} elements PASS — cluster {'PASS' if p2_cluster_pass else 'FAIL'}",
        f"- P3 (null battery beat ≥80%): {n_p3}/{n_elements} elements PASS — cluster {'PASS' if p3_cluster_pass else 'FAIL'}",
        "",
        "## Per-element",
        "",
        "| Z | Sym | cipher_modes | found | missing | mean_resid° | P1 | P2 | P3_frac |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in element_summaries:
        lines.append(
            f"| {e['Z']} | {e['symbol']} | {e['n_cipher_modes']} | {e['n_modes_ok']} | "
            f"{e['n_modes_missing']} | "
            f"{e['mean_ngon_residual_deg']:.2f} | "
            f"{'✓' if e['verdicts']['P1_all_modes_found'] else '✗'} | "
            f"{'✓' if e['verdicts']['P2_residual_pass'] else ('~' if e['verdicts']['P2_residual_partial'] else '✗')} | "
            f"{e['verdicts']['P3_null_battery_frac_beating']*100:.0f}% |"
        )
    (pilot_agg_root / "pilot_report.md").write_text("\n".join(lines) + "\n")
    return pilot_summary


def main():
    import argparse
    global N_SIDES, N_RADIAL, BOUNDARY_RESOLUTION, PILOT_TAG
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n-sides", type=int, default=DEFAULT_N_SIDES,
                   help="Polygon plate sides (24 = approx circular; 4 = square; 3 = triangle)")
    p.add_argument("--n-radial", type=int, default=DEFAULT_N_RADIAL)
    p.add_argument("--boundary-resolution", type=int, default=DEFAULT_BOUNDARY_RESOLUTION)
    p.add_argument("--tag", type=str, default=None,
                   help="Output dir tag (default: <n_sides>gon)")
    args = p.parse_args()

    N_SIDES = args.n_sides
    N_RADIAL = args.n_radial
    BOUNDARY_RESOLUTION = args.boundary_resolution
    if args.tag is None:
        PILOT_TAG = {3: "triangle", 4: "square", 5: "pentagon",
                     6: "hexagon", 7: "heptagon"}.get(N_SIDES, f"{N_SIDES}gon")
    else:
        PILOT_TAG = args.tag

    print(f"=== Engine 1 Chladni per-element pilot ({PILOT_TAG}) ===")
    print(f"Pre-reg: tests/test_engine1_chladni_per_element_5elem_2026-05-26.md")
    print(f"Plate: regular {N_SIDES}-gon, n_radial={N_RADIAL}, boundary_resolution={BOUNDARY_RESOLUTION}")
    print(f"Elements: {[s for _, s in ELEMENTS]}")
    print()

    plate = solve_plate_keep_vectors()
    print(f"[plate] solved {len(plate['vals'])} modes")

    print(f"\n[classify] computing m_dominant + radial-rank for each eigenmode...")
    modes_info = classify_all_modes(plate)

    rng = np.random.default_rng(SEED)
    element_summaries = []
    for Z, sym in ELEMENTS:
        result = run_element(Z, sym, modes_info, plate, rng)
        element_summaries.append(result)

    print(f"\n[aggregate] writing pilot summary...")
    summary = write_pilot_summary(element_summaries)

    print(f"\n=== CLUSTER VERDICT: {summary['cluster_verdict']['overall_verdict']} ===")
    print(f"P1: {summary['cluster_verdict']['P1_pass_count']}/{summary['cluster_verdict']['n_elements']} pass")
    print(f"P2: {summary['cluster_verdict']['P2_pass_count']}/{summary['cluster_verdict']['n_elements']} pass")
    print(f"P3: {summary['cluster_verdict']['P3_pass_count']}/{summary['cluster_verdict']['n_elements']} pass")
    print(f"Outputs:")
    print(f"  - Per-element: {ELEMENTS_ROOT}/<NNN>_<sym>/engine1_chladni_pilot_{PILOT_TAG}/")
    print(f"  - Pilot agg:   {PILOT_AGG_BASE}/engine1_chladni_pilot_5elem_{PILOT_TAG}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
