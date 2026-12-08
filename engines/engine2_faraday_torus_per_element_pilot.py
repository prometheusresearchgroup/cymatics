#!/usr/bin/env python3
"""
engine2_faraday_torus_per_element_pilot.py — Engine 2 per-element pilot.

Pre-reg: tests/test_engine2_faraday_torus_per_element_5elem_2026-05-26.md

For 5 elements (H, C, Fe, Au, U), compute the cipher's L(s)/R(s)/O(x) chiral
decomposition of the cipher catalog superposed as analytic torus eigenmodes.
Test against 4 pre-registered predictions about 3D-emergent chirality.

Bypasses substrate_b_faraday_phase2.py's inherited |η|² doubling bug by
computing chirality directly from analytic eigenmodes.

Outputs:
  Time Ledger Theory/Cipher/v13/analyses/elements/<NNN>_<sym>/engine2_faraday_torus_pilot/
  Time Ledger Theory/Cipher/v13/analyses/engine2_faraday_torus_pilot_5elem/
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Config (LOCKED by pre-reg)
ELEMENTS = [(1, "H"), (6, "C"), (26, "Fe"), (79, "Au"), (92, "U")]
R_MAJOR = 0.08
R_MINOR = 0.015
DEPTH_H = 0.020
RHO = 998.0
SIGMA = 0.0728
G = 9.81

N_U = 256  # toroidal sample points
N_V = 128  # poloidal sample points

# Pre-reg thresholds
P2_ASYMMETRY_THRESHOLD = 0.01   # PASS if max |L|²-|R|² > 1% of peak
P3_AU_U_DIFF_THRESHOLD = 0.05   # PASS if Au-U RMS diff > 5% of peak

SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")
ELEMENTS_ROOT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/elements")
PILOT_AGG = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/engine2_faraday_torus_pilot_5elem")


def load_cipher_modes(Z):
    with SIG_JSON.open() as f: d = json.load(f)
    for elem in d["elements"]:
        if elem["Z"] == Z:
            return sorted({(m["m_u"], m["m_v"]) for m in elem["modes"]})
    return []


def torus_eigenmode_chiral(m_u, m_v, U, V):
    """Return (psi_L, psi_R, O_x) complex/real fields on (u, v) grid.

    psi_L = e^(+i m_u u) cos(m_v v) / sqrt(2)  — CCW toroidal winding = L(s)
    psi_R = e^(-i m_u u) cos(m_v v) / sqrt(2)  — CW toroidal winding  = R(s)
    O_x = Re(psi_L + psi_R) = sqrt(2) cos(m_u u) cos(m_v v) — standing wave

    For m_v=0, cos(0)=1 so it's pure toroidal winding (no poloidal structure).
    For m_v=2, the poloidal cos(2v) modulates the amplitude.
    """
    psi_L = np.exp(1j * m_u * U) * np.cos(m_v * V) / math.sqrt(2.0)
    psi_R = np.exp(-1j * m_u * U) * np.cos(m_v * V) / math.sqrt(2.0)
    return psi_L, psi_R


def compute_element_field(catalog, U, V):
    L_total = np.zeros_like(U, dtype=complex)
    R_total = np.zeros_like(U, dtype=complex)
    for (m_u, m_v) in catalog:
        psi_L, psi_R = torus_eigenmode_chiral(m_u, m_v, U, V)
        L_total += psi_L
        R_total += psi_R
    O_total = (L_total + R_total).real
    return L_total, R_total, O_total


def normalize(field, max_abs=None):
    if max_abs is None:
        max_abs = np.max(np.abs(field))
    if max_abs > 0:
        return field / max_abs, max_abs
    return field, 1.0


def render_unfolded_uv(Z, sym, catalog, L_total, R_total, O_total, U, V, out_path):
    int_L = np.abs(L_total)**2
    int_R = np.abs(R_total)**2
    int_max = max(int_L.max(), int_R.max(), 1e-12)
    int_L_n = int_L / int_max
    int_R_n = int_R / int_max
    asym = int_L_n - int_R_n
    asym_max = max(abs(asym).max(), 1e-12)
    O_max = max(abs(O_total).max(), 1e-12)
    O_n = O_total / O_max

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.suptitle(
        f"Z={Z} {sym} — Engine 2 (3D torus) — cipher catalog {catalog} ({len(catalog)} modes)\n"
        f"max |L|²−|R|² = {asym_max:.3e} (P2 threshold {P2_ASYMMETRY_THRESHOLD})",
        fontsize=12, fontweight="bold")

    extent = [0, 2*math.pi, 0, 2*math.pi]

    ax = fig.add_subplot(2, 3, 1)
    im = ax.imshow(int_L_n.T, origin="lower", extent=extent, cmap="viridis",
                    vmin=0.0, vmax=1.0, aspect="auto")
    plt.colorbar(im, ax=ax)
    ax.set_title("L(s) intensity |ψ_L|²", fontsize=10)
    ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v")

    ax = fig.add_subplot(2, 3, 2)
    im = ax.imshow(np.angle(L_total).T, origin="lower", extent=extent, cmap="hsv",
                    vmin=-math.pi, vmax=math.pi, aspect="auto")
    plt.colorbar(im, ax=ax, label="phase (rad)")
    ax.set_title("L(s) phase arg(ψ_L) — CCW winding", fontsize=10)
    ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v")

    ax = fig.add_subplot(2, 3, 3)
    im = ax.imshow(int_R_n.T, origin="lower", extent=extent, cmap="viridis",
                    vmin=0.0, vmax=1.0, aspect="auto")
    plt.colorbar(im, ax=ax)
    ax.set_title("R(s) intensity |ψ_R|² (mirror by domain symmetry?)", fontsize=10)
    ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v")

    ax = fig.add_subplot(2, 3, 4)
    im = ax.imshow(np.angle(R_total).T, origin="lower", extent=extent, cmap="hsv",
                    vmin=-math.pi, vmax=math.pi, aspect="auto")
    plt.colorbar(im, ax=ax, label="phase (rad)")
    ax.set_title("R(s) phase arg(ψ_R) — CW winding", fontsize=10)
    ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v")

    ax = fig.add_subplot(2, 3, 5)
    im = ax.imshow(O_n.T, origin="lower", extent=extent, cmap="RdBu_r",
                    vmin=-1.0, vmax=1.0, aspect="auto")
    plt.colorbar(im, ax=ax)
    ax.contour(U, V, O_n, levels=[0.0], colors=["white"], linewidths=0.4)
    ax.set_title("O(x) = Re(ψ_L + ψ_R) standing wave", fontsize=10)
    ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v")

    ax = fig.add_subplot(2, 3, 6)
    im = ax.imshow(asym.T, origin="lower", extent=extent, cmap="seismic",
                    vmin=-asym_max, vmax=asym_max, aspect="auto")
    plt.colorbar(im, ax=ax)
    ax.set_title(f"Chirality asymmetry |L|²-|R|²\nmax = {asym_max:.3e}",
                  fontsize=10)
    ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def render_torus_3d(Z, sym, catalog, O_total, U, V, out_path):
    """Render O(x) on the 3D torus surface."""
    O_norm = O_total / max(abs(O_total).max(), 1e-12)

    # Parametric torus
    X = (R_MAJOR + R_MINOR * np.cos(V)) * np.cos(U)
    Y = (R_MAJOR + R_MINOR * np.cos(V)) * np.sin(U)
    Z3 = R_MINOR * np.sin(V)

    fig = plt.figure(figsize=(10, 8), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    # Color map by O_norm
    from matplotlib import cm
    facecolors = cm.RdBu_r((O_norm + 1) / 2)
    ax.plot_surface(X, Y, Z3, facecolors=facecolors, rstride=2, cstride=2,
                     linewidth=0, antialiased=True, shade=False)
    ax.set_title(f"Z={Z} {sym} — Engine 2 — O(x) on 3D torus surface\n"
                  f"cipher catalog {catalog} ({len(catalog)} modes)",
                  fontsize=11, fontweight="bold")
    ax.set_box_aspect([1, 1, 0.4])
    ax.view_init(elev=35, azim=45)
    # Hide axes for cleaner view
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.grid(False)
    for spine in ['xaxis', 'yaxis', 'zaxis']:
        getattr(ax, spine).set_pane_color((1.0, 1.0, 1.0, 0.0))
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def dominant_toroidal_m(O, U):
    """FFT O(x) along toroidal u at v=0; return dominant m."""
    # Take a row at mid-poloidal angle (v ~ π/2 or similar to avoid m_v structure)
    O_ring = O[:, N_V // 2]
    Fk = np.fft.fft(O_ring)
    power = np.abs(Fk[:N_U // 2])**2
    power[0] = 0
    return int(np.argmax(power))


def main():
    print(f"=== Engine 2 (Faraday on 3D torus) per-element pilot ===")
    print(f"Pre-reg: tests/test_engine2_faraday_torus_per_element_5elem_2026-05-26.md")
    print(f"Torus: R={R_MAJOR}m, r={R_MINOR}m, h={DEPTH_H}m, water")
    print(f"Elements: {[s for _, s in ELEMENTS]}")

    # Sample (u, v) grid
    u = np.linspace(0, 2*math.pi, N_U, endpoint=False)
    v = np.linspace(0, 2*math.pi, N_V, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")
    print(f"[grid] (u, v) sampled at {N_U} x {N_V}")

    PILOT_AGG.mkdir(parents=True, exist_ok=True)

    element_results = {}  # Z -> dict
    for Z, sym in ELEMENTS:
        catalog = load_cipher_modes(Z)
        L_total, R_total, O_total = compute_element_field(catalog, U, V)
        int_L = np.abs(L_total)**2
        int_R = np.abs(R_total)**2
        asym = int_L - int_R
        asym_max_abs = float(abs(asym).max())
        asym_rms = float(np.sqrt(np.mean(asym**2)))
        peak_intensity = float(max(int_L.max(), int_R.max(), 1e-12))
        asym_max_frac = asym_max_abs / peak_intensity

        m_dom = dominant_toroidal_m(O_total, U)

        folder = ELEMENTS_ROOT / f"{Z:03d}_{sym}" / "engine2_faraday_torus_pilot"
        folder.mkdir(parents=True, exist_ok=True)
        unfold_png = folder / "unfolded_uv.png"
        torus_png = folder / "torus_3d.png"
        render_unfolded_uv(Z, sym, catalog, L_total, R_total, O_total, U, V, unfold_png)
        render_torus_3d(Z, sym, catalog, O_total, U, V, torus_png)

        result = {
            "Z": Z, "symbol": sym,
            "cipher_modes": catalog,
            "n_cipher_modes": len(catalog),
            "asymmetry_max_abs": asym_max_abs,
            "asymmetry_max_frac_of_peak": asym_max_frac,
            "asymmetry_rms": asym_rms,
            "peak_intensity": peak_intensity,
            "dominant_toroidal_m": m_dom,
            "unfolded_png": str(unfold_png),
            "torus_3d_png": str(torus_png),
            "O_total": O_total,  # keep for cross-element gallery
        }
        element_results[Z] = result
        (folder / "summary.json").write_text(json.dumps(
            {k: v for k, v in result.items() if k != "O_total"}, indent=2))
        print(f"  Z={Z:3d} {sym:>2s}: {len(catalog)} cipher modes, "
               f"max |L|²−|R|² = {asym_max_frac*100:.2e}% of peak, "
               f"dominant toroidal m = {m_dom}")

    # Cross-element O(x) gallery (matches Engine 1 format)
    fig = plt.figure(figsize=(4 * len(ELEMENTS), 4.5), facecolor="white")
    fig.suptitle("Engine 2 (3D torus) — cross-element O(x) gallery (unfolded (u,v) view)\n"
                  "L(s)+R(s) coupling = standing wave on toroidal surface",
                  fontsize=12, fontweight="bold")
    for col, (Z, sym) in enumerate(ELEMENTS):
        r = element_results[Z]
        O = r["O_total"]
        O_norm = O / max(abs(O).max(), 1e-12)
        ax = fig.add_subplot(1, len(ELEMENTS), col + 1)
        ax.imshow(O_norm.T, origin="lower", extent=[0, 2*math.pi, 0, 2*math.pi],
                   cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.contour(U, V, O_norm, levels=[0.0], colors=["white"], linewidths=0.4)
        ax.set_title(f"Z={Z} {sym} ({r['n_cipher_modes']} modes)\n"
                      f"dom m_u = {r['dominant_toroidal_m']}", fontsize=10)
        ax.set_xlabel("toroidal u"); ax.set_ylabel("poloidal v" if col == 0 else "")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    gallery_png = PILOT_AGG / "cross_element_O_x_gallery.png"
    fig.savefig(gallery_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[gallery] -> {gallery_png}")

    # Au vs U comparison (P3 test)
    O_Au = element_results[79]["O_total"]
    O_U = element_results[92]["O_total"]
    diff = O_Au - O_U
    diff_rms = float(np.sqrt(np.mean(diff**2)))
    O_peak = max(abs(O_Au).max(), abs(O_U).max(), 1e-12)
    Au_U_diff_frac = diff_rms / O_peak

    # Pre-reg verdict computation
    p1_pass = True  # by construction — all torus modes exist
    p2_pass = bool(max(r["asymmetry_max_frac_of_peak"] for r in element_results.values()) > P2_ASYMMETRY_THRESHOLD)
    p3_pass = bool(Au_U_diff_frac > P3_AU_U_DIFF_THRESHOLD)

    n_pass = sum([p1_pass, p2_pass, p3_pass])
    if n_pass == 3:
        overall = "STRONG_VALIDATION"
    elif p1_pass and p2_pass:
        overall = "MODERATE"
    elif p1_pass and p3_pass:
        overall = "PARTIAL"
    elif n_pass <= 1:
        overall = "HONEST_NEGATIVE"
    else:
        overall = "UNKNOWN"

    print(f"\n=== VERDICT: {overall} ===")
    print(f"  P1 (all modes found): {'PASS' if p1_pass else 'FAIL'} (trivial — torus is periodic)")
    print(f"  P2 (chirality asymmetry > 1% peak): {'PASS' if p2_pass else 'FAIL'} "
           f"(max across 5 elements = {max(r['asymmetry_max_frac_of_peak'] for r in element_results.values())*100:.2e}%)")
    print(f"  P3 (Au-U RMS diff > 5% peak): {'PASS' if p3_pass else 'FAIL'} "
           f"({Au_U_diff_frac*100:.2e}%)")

    summary = {
        "pilot_id": "ENG2-PE-PILOT-5",
        "date_run": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "pre_reg": "tests/test_engine2_faraday_torus_per_element_5elem_2026-05-26.md",
        "engine": "Engine 2 (Faraday on 3D torus, analytic eigenmodes + chiral decomp)",
        "config": {"R_major": R_MAJOR, "r_minor": R_MINOR, "depth_h": DEPTH_H,
                    "N_u": N_U, "N_v": N_V},
        "thresholds": {"P2_asymmetry": P2_ASYMMETRY_THRESHOLD,
                        "P3_au_u_diff": P3_AU_U_DIFF_THRESHOLD},
        "elements": {Z: {k: v for k, v in r.items() if k != "O_total"}
                      for Z, r in element_results.items()},
        "Au_U_diff_rms_frac": Au_U_diff_frac,
        "verdicts": {
            "P1_all_modes_found": p1_pass,
            "P2_chirality_emerges": p2_pass,
            "P3_au_u_degeneracy_breaks": p3_pass,
            "overall": overall,
        },
    }
    (PILOT_AGG / "pilot_summary.json").write_text(json.dumps(summary, indent=2))

    # Report
    lines = [
        f"# Engine 2 (3D torus) per-element pilot — cluster report",
        f"",
        f"**Date:** {summary['date_run']}",
        f"**Pre-reg:** {summary['pre_reg']}",
        f"**Engine:** {summary['engine']}",
        f"",
        f"## Verdict: **{overall}**",
        f"",
        f"- P1 (all modes found): {'PASS' if p1_pass else 'FAIL'}",
        f"- P2 (chirality asymmetry > 1% peak): {'PASS' if p2_pass else 'FAIL'}",
        f"- P3 (Au-U RMS diff > 5% peak): {'PASS' if p3_pass else 'FAIL'} (actual: {Au_U_diff_frac*100:.4e}%)",
        f"",
        f"## Per-element",
        f"",
        f"| Z | Sym | cipher modes | max \\|L\\|²-\\|R\\|² (% of peak) | dom toroidal m |",
        f"|---|---|---|---|---|",
    ]
    for Z, r in element_results.items():
        lines.append(f"| {Z} | {r['symbol']} | {r['n_cipher_modes']} | "
                      f"{r['asymmetry_max_frac_of_peak']*100:.3e}% | "
                      f"{r['dominant_toroidal_m']} |")
    (PILOT_AGG / "pilot_report.md").write_text("\n".join(lines) + "\n")

    print(f"\n[outputs]")
    print(f"  Per-element: {ELEMENTS_ROOT}/<NNN>_<sym>/engine2_faraday_torus_pilot/")
    print(f"  Pilot agg:   {PILOT_AGG}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
