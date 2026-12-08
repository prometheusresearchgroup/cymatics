#!/usr/bin/env python3
"""
extract_chirality_2d_layer.py — Engine 3 chirality + 2D-layer extractor.

Pre-reg: tests/test_engine3_basilisk_chirality_2d_extractor_2026-05-26.md (ENG3-EXT-CHIRALITY-V1)

Reads a Basilisk-extracted eta_frames.nc (η surface in polar (r, θ) coords)
and computes:

  1. L(s)/R(s) chiral OAM decomposition via complex Fourier on θ
  2. |L|² - |R|² asymmetry observable (cipher 3D-emergent chirality prediction test)
  3. m_u modal decomposition + dominant m (comparison to Engines 1/2 baseline)
  4. Pre-registered P1 + P2 verdicts

Inputs: eta_frames.nc with eta_field shape (time, r, theta), r, theta coords.

Outputs (per run analyzed):
  <run_dir>/chirality_extraction.json
  <run_dir>/chirality_panels.png
  <run_dir>/spectral_decomposition.png

Usage:
  python3 extract_chirality_2d_layer.py <eta_frames.nc> [--out-dir DIR] [--drive-condition-m M]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr

# Pre-reg thresholds (LOCKED)
P1_ASYMMETRY_THRESHOLD = 0.01  # 1% of peak
P2_MODE_TOLERANCE = 1          # m_dominant ∈ predicted ± 1 = PARTIAL/PASS


def load_eta(nc_path):
    ds = xr.open_dataset(nc_path)
    eta = ds["eta_field"].values  # shape (time, r, theta)
    r = ds["r"].values
    theta = ds["theta"].values
    t = ds["t"].values
    attrs = dict(ds.attrs)
    return eta, r, theta, t, attrs


def extract_chirality(eta, r, theta, t_late_frac=0.5):
    """Return chirality + m_u observables from η field.

    Time-average over the late portion of the simulation to capture the
    established standing-wave / mode-locked response.
    """
    # Sanitize: extract_eta_frames.py polar regrid can produce NaN at edge cells
    # — replace with zero so FFTs don't propagate NaN
    nan_frac = float(np.isnan(eta).mean())
    eta = np.nan_to_num(eta, nan=0.0)
    if nan_frac > 0:
        print(f"[extract] sanitized {nan_frac*100:.4f}% NaN cells in eta field")

    n_t = eta.shape[0]
    t_start = int(n_t * t_late_frac)
    eta_avg = np.mean(eta[t_start:], axis=0)   # shape (r, theta)

    n_theta = len(theta)
    # FFT along theta axis (positive + negative m frequencies)
    F = np.fft.fft(eta_avg, axis=1)  # shape (r, theta)
    M = n_theta // 2

    # Split complex Fourier into L (+m, CCW OAM) and R (-m, CW OAM) components
    # F[k] for k > 0  → CCW; F[N-k] = conj(F[k]) for real signals BUT
    # we want CHIRAL components from the complex spectrum directly
    # For a real signal, |F[+m]| = |F[-m]|, so chirality would be zero by definition
    # The way to get chirality from a real η is to use the time-evolved complex
    # representation: ψ(r,θ,t) = η(r,θ,t) + i·H[η](r,θ,t) where H is Hilbert in time
    # OR to detect rotating-wave components from time-varying complex amplitudes
    #
    # Simpler approach using time-evolution: a CCW traveling wave at +m has
    # eta(θ, t) = cos(mθ - ωt) — at fixed θ, varies as cos(ωt - mθ)
    # A CW traveling wave at +m has eta(θ, t) = cos(mθ + ωt)
    # Time-resolved analytic signal in θ × t gives the chirality directly.

    # Use full time-resolved 2D FFT on (θ, t) to detect rotating components
    # ψ_complex(r, m, ω) — separate +m+ω (CCW) vs +m-ω (CW) by sign of m × ω product
    # We'll do this on the FULL eta array, not the time-averaged
    # For each radius row, FFT in 2D (theta, t)
    n_r = eta.shape[1]
    L_total_intensity = np.zeros(n_r)
    R_total_intensity = np.zeros(n_r)
    L_per_m = np.zeros(M)
    R_per_m = np.zeros(M)

    # Use FFT in (theta, t) per radius
    # eta_r shape (time, theta), 2D FFT gives F[omega_idx, m_idx]
    # Spectral content at (+m, +ω) = CCW; (+m, -ω) = CW
    n_t_fft = eta.shape[0]
    omega_max = n_t_fft // 2
    for ri in range(n_r):
        eta_r = eta[:, ri, :]  # (time, theta)
        # 2D FFT: rows = time, cols = theta
        F_2d = np.fft.fft2(eta_r)  # (omega, m)
        # Power spectrum (use only positive-omega half for rotation handedness)
        # Spectral mass at (+m, +omega): CCW = L; at (+m, -omega) = (-m, +omega) by conjugacy = CW = R
        # For each (m, omega) with m > 0, omega > 0: L
        # For each (m, omega) with m > 0, omega < 0 (i.e. n_t - omega): R
        # Sum power over omega for each m
        for m_idx in range(1, M):
            # SIGN CONVENTION (corrected 2026-05-27 after diagnostic test):
            # CCW wave cos(mθ − ωt) = 0.5[e^{i(mθ−ωt)} + e^{−i(mθ−ωt)}]
            #   = 0.5[e^{imθ}e^{−iωt} + e^{−imθ}e^{iωt}]
            # Spectral content for CCW wave is at (+m, −ω) and (−m, +ω).
            # For positive-m bucket, that's NEGATIVE-omega half → CCW = L
            #
            # CW wave cos(mθ + ωt) has spectral content at (+m, +ω) and (−m, −ω).
            # Positive-m bucket: POSITIVE-omega half → CW = R
            #
            # (Diagnostic verified: synthetic cos(mθ − ωt) returns 97.8% in CCW bucket.)
            L_power = np.sum(np.abs(F_2d[omega_max:, m_idx])**2)    # +m, −ω = CCW = L
            R_power = np.sum(np.abs(F_2d[1:omega_max, m_idx])**2)   # +m, +ω = CW = R
            L_per_m[m_idx] += L_power * r[ri]   # area-weight by r
            R_per_m[m_idx] += R_power * r[ri]
        L_total_intensity[ri] = np.sum(L_per_m)
        R_total_intensity[ri] = np.sum(R_per_m)

    L_total = float(np.sum(L_per_m))
    R_total = float(np.sum(R_per_m))
    asymmetry_norm = (L_total - R_total) / max(L_total + R_total, 1e-20)
    asymmetry_max_abs_per_m = float(np.max(np.abs(L_per_m - R_per_m)))
    peak_per_m = float(np.max(L_per_m + R_per_m))
    asymmetry_max_frac = asymmetry_max_abs_per_m / max(peak_per_m, 1e-20)

    # Spatial power per m (sum of L + R, time-and-r-integrated)
    spectrum_m = L_per_m + R_per_m
    # Exclude m=0 from dominant-m search (DC)
    if len(spectrum_m) > 1:
        m_dominant = int(np.argmax(spectrum_m[1:]) + 1)
    else:
        m_dominant = 0

    return {
        "eta_avg": eta_avg,
        "asymmetry_normalized": float(asymmetry_norm),
        "asymmetry_max_abs_per_m": asymmetry_max_abs_per_m,
        "asymmetry_max_frac_of_peak": asymmetry_max_frac,
        "L_total": L_total, "R_total": R_total,
        "L_per_m": L_per_m.tolist(),
        "R_per_m": R_per_m.tolist(),
        "spectrum_m": spectrum_m.tolist(),
        "m_dominant": m_dominant,
        "t_late_start_frac": t_late_frac,
        "n_frames_used": n_t_fft - int(n_t_fft * t_late_frac),
    }


def render_panels(result, eta, r, theta, run_label, out_path, predicted_m):
    """6-panel render matching Engines 1/2 format for cross-substrate comparison."""
    eta_avg = result["eta_avg"]
    L_per_m = np.array(result["L_per_m"])
    R_per_m = np.array(result["R_per_m"])
    spectrum_m = np.array(result["spectrum_m"])
    M = len(spectrum_m)

    # Polar mesh for visualization
    R_g, Th_g = np.meshgrid(r, theta, indexing="ij")
    X = R_g * np.cos(Th_g)
    Y = R_g * np.sin(Th_g)

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    fig.suptitle(
        f"Engine 3 (Basilisk 3D) — chirality + 2D-layer extraction — {run_label}\n"
        f"L(s) vs R(s) chiral OAM decomposition + m_u catalog match\n"
        f"asymmetry max = {result['asymmetry_max_frac_of_peak']*100:.3e}% of peak  |  "
        f"m_dominant = {result['m_dominant']} (predicted {predicted_m})",
        fontsize=11, fontweight="bold")

    # Panel 1: time-averaged η field on the disk
    ax = fig.add_subplot(2, 3, 1)
    eta_max = max(abs(eta_avg).max(), 1e-12)
    pcm = ax.pcolormesh(X, Y, eta_avg / eta_max, shading="auto",
                         cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(pcm, ax=ax)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("time-averaged η field (Re)", fontsize=10)

    # Panel 2: |η|² intensity
    ax = fig.add_subplot(2, 3, 2)
    intensity = (eta_avg / eta_max) ** 2
    pcm = ax.pcolormesh(X, Y, intensity, shading="auto", cmap="inferno",
                         vmin=0, vmax=1)
    plt.colorbar(pcm, ax=ax)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("time-averaged |η|² intensity", fontsize=10)

    # Panel 3: L-per-m vs R-per-m bar chart
    ax = fig.add_subplot(2, 3, 3)
    m_range = np.arange(1, min(M, 15))
    width = 0.4
    ax.bar(m_range - width/2, L_per_m[1:len(m_range)+1], width, label="L (CCW)", color="#2a9df4")
    ax.bar(m_range + width/2, R_per_m[1:len(m_range)+1], width, label="R (CW)", color="#f4762a")
    ax.set_xlabel("m"); ax.set_ylabel("integrated power")
    ax.set_title("L(s) vs R(s) per m  (cipher chirality observable)", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xticks(m_range)

    # Panel 4: asymmetry per m
    ax = fig.add_subplot(2, 3, 4)
    asym_per_m = L_per_m - R_per_m
    ax.bar(m_range, asym_per_m[1:len(m_range)+1], color="#999")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("m"); ax.set_ylabel("L−R")
    ax.set_title(f"chirality asymmetry per m  (max = {result['asymmetry_max_frac_of_peak']*100:.2e}% of peak)",
                  fontsize=10)
    ax.set_xticks(m_range)

    # Panel 5: spectrum
    ax = fig.add_subplot(2, 3, 5)
    ax.bar(m_range, spectrum_m[1:len(m_range)+1], color="#444")
    ax.axvline(predicted_m, color="green", linewidth=1.5, linestyle="--",
                label=f"cipher predicted m = {predicted_m}")
    ax.axvline(result["m_dominant"], color="red", linewidth=1.5, linestyle=":",
                label=f"observed dom m = {result['m_dominant']}")
    ax.set_xlabel("m"); ax.set_ylabel("total power (L + R)")
    ax.set_title("m_u modal spectrum (cipher 2D-layer reading)", fontsize=10)
    ax.legend(fontsize=8); ax.set_xticks(m_range)

    # Panel 6: verdict summary text
    ax = fig.add_subplot(2, 3, 6)
    ax.axis("off")
    p1_verdict = "PASS" if result["asymmetry_max_frac_of_peak"] > P1_ASYMMETRY_THRESHOLD else "FAIL"
    p2_pass = result["m_dominant"] == predicted_m
    p2_partial = abs(result["m_dominant"] - predicted_m) <= P2_MODE_TOLERANCE
    p2_verdict = "PASS" if p2_pass else ("PARTIAL" if p2_partial else "FAIL")
    text = (
        f"PRE-REG VERDICTS (ENG3-EXT-CHIRALITY-V1)\n\n"
        f"P1 — chirality emerges (>1% of peak):\n"
        f"    observed: {result['asymmetry_max_frac_of_peak']*100:.3e}% of peak\n"
        f"    verdict: {p1_verdict}\n\n"
        f"P2 — dominant m matches cipher prediction:\n"
        f"    predicted m = {predicted_m}\n"
        f"    observed m = {result['m_dominant']}\n"
        f"    verdict: {p2_verdict}\n\n"
        f"Comparison to Engines 1+2:\n"
        f"  E1 (Chladni 2D disk):    0.00% asymmetry\n"
        f"  E2 (Faraday 3D torus):   0.00% asymmetry\n"
        f"  E3 (Basilisk 3D fluid):  {result['asymmetry_max_frac_of_peak']*100:.3e}%\n\n"
        f"If P1 PASS: 3D-emergent chirality confirmed\n"
        f"If P1 FAIL: surface projection cancels handedness,\n"
        f"  helicity-volume test (ENG3-EXT-HELICITY-V1) is next\n"
    )
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=9,
             verticalalignment="top", family="monospace")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    return {"P1_verdict": p1_verdict, "P2_verdict": p2_verdict,
             "P1_pass": p1_verdict == "PASS",
             "P2_pass": p2_pass}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("eta_frames_nc", type=Path, help="Path to eta_frames.nc")
    p.add_argument("--out-dir", type=Path, default=None,
                    help="Output dir (default: parent of eta_frames_nc)")
    p.add_argument("--run-label", type=str, default=None,
                    help="Label for the run (default: filename stem)")
    p.add_argument("--predicted-m", type=int, default=2,
                    help="Cipher-predicted dominant m for this drive (default 2 for A_s1 disk m=2,n=1)")
    p.add_argument("--t-late-frac", type=float, default=0.5,
                    help="Fraction of frames to start averaging from (default 0.5 = second half)")
    args = p.parse_args()

    out_dir = args.out_dir or args.eta_frames_nc.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    run_label = args.run_label or args.eta_frames_nc.stem

    print(f"[extract] reading {args.eta_frames_nc}")
    eta, r, theta, t, attrs = load_eta(args.eta_frames_nc)
    print(f"[extract] eta shape: {eta.shape}, t range: {t[0]:.3f} – {t[-1]:.3f}s, "
           f"n_r = {len(r)}, n_theta = {len(theta)}")

    print(f"[extract] computing chirality + m_u decomposition (t_late_frac = {args.t_late_frac})")
    result = extract_chirality(eta, r, theta, t_late_frac=args.t_late_frac)
    print(f"[extract] L_total = {result['L_total']:.3e}, R_total = {result['R_total']:.3e}")
    print(f"[extract] asymmetry normalized = {result['asymmetry_normalized']:.3e}")
    print(f"[extract] asymmetry max per m  = {result['asymmetry_max_frac_of_peak']*100:.3e}% of peak")
    print(f"[extract] dominant m = {result['m_dominant']} (predicted {args.predicted_m})")

    panels_png = out_dir / "chirality_panels.png"
    print(f"[render] writing panels to {panels_png}")
    verdict = render_panels(result, eta, r, theta, run_label, panels_png,
                              predicted_m=args.predicted_m)

    # JSON output (strip eta_avg array)
    json_out = {k: v for k, v in result.items() if k != "eta_avg"}
    json_out["run_label"] = run_label
    json_out["eta_frames_nc"] = str(args.eta_frames_nc)
    json_out["predicted_m"] = args.predicted_m
    json_out["P1_threshold"] = P1_ASYMMETRY_THRESHOLD
    json_out["P2_mode_tolerance"] = P2_MODE_TOLERANCE
    json_out["P1_verdict"] = verdict["P1_verdict"]
    json_out["P2_verdict"] = verdict["P2_verdict"]
    json_out["P1_pass"] = bool(verdict["P1_pass"])
    json_out["P2_pass"] = bool(verdict["P2_pass"])
    json_out["date_run"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    json_path = out_dir / "chirality_extraction.json"
    json_path.write_text(json.dumps(json_out, indent=2))
    print(f"[render] writing JSON to {json_path}")

    print(f"\n=== VERDICT ===")
    print(f"  P1 (chirality > 1% peak): {verdict['P1_verdict']}")
    print(f"  P2 (m_dominant matches cipher prediction): {verdict['P2_verdict']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
