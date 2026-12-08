#!/usr/bin/env python3
"""
compare_eta_to_cipher.py — Phase 3c: measure cipher observables from
eta_frames.nc and apply locked verdict thresholds per pre-reg.

Pipeline:
  1. Read eta_frames.nc (output of extract_eta_frames.py)
  2. Compute the 5 cipher observables (O_A through O_E)
  3. Apply per-observable PASS/FAIL per pre-reg thresholds
  4. Apply overall verdict
  5. Emit JSON verdict report co-located with input

Operates as a pure adapter; does NOT contain cipher physics — only
measures what the cipher predicted and reports pass/fail.

Pre-reg: tests/test_basilisk_4d_regime_production_2026_05_25.md §2.1-§2.3
"""

import argparse
import json
import sys
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Optional, Sequence

import numpy as np
import netCDF4 as nc


# =============================================================================
# Cipher pre-registered predictions (LOCKED, do not modify without new pre-reg)
# =============================================================================

CIPHER_VOCAB_M = {2, 3, 5, 7}                                # cipher's m-values
CIPHER_VOCAB_N = {1, 2, 3}                                   # cipher's n-values
CIPHER_VOCAB_M_FOR_4D_DOMINANT = {(2, 1), (2, 2), (3, 1), (3, 2), (5, 1)}
CIPHER_EVEN_M_VOCAB = {2, 4, 6}                              # K=2 outer × inner trinality factor
CIPHER_OAM_PREDICTION = 2                                    # K=2 outer at 4D


# =============================================================================
# Observable computations
# =============================================================================

@dataclass
class ObservableResult:
    """Per-observable result."""
    name: str
    value: object                # observable raw value (varies per O)
    cipher_prediction: object    # what cipher said it should be
    verdict: str                 # "PASS" or "FAIL"
    note: str = ""


def _modal_amplitude(ds: nc.Dataset, frame_idx: int) -> np.ndarray:
    """Return |A_modal| array at a given frame index."""
    re = ds.variables["modal_amplitudes_real"][frame_idx]
    im = ds.variables["modal_amplitudes_imag"][frame_idx]
    return np.sqrt(re ** 2 + im ** 2)


def _modal_phase(ds: nc.Dataset, frame_idx: int, mode_idx: int) -> float:
    """Return phase of one modal amplitude at a frame."""
    re = ds.variables["modal_amplitudes_real"][frame_idx, mode_idx]
    im = ds.variables["modal_amplitudes_imag"][frame_idx, mode_idx]
    return float(np.arctan2(im, re))


def observable_A_dominant_mode(ds: nc.Dataset) -> ObservableResult:
    """O_A — Dominant (m, n) Bessel mode at final frame.

    Cipher prediction: (m, n) ∈ CIPHER_VOCAB_M_FOR_4D_DOMINANT.
    """
    labels = ds.variables["mode_labels"][:]
    A_final = _modal_amplitude(ds, -1)
    idx = int(np.argmax(A_final))
    m, n = int(labels[idx, 0]), int(labels[idx, 1])

    verdict = "PASS" if (m, n) in CIPHER_VOCAB_M_FOR_4D_DOMINANT else "FAIL"
    return ObservableResult(
        name="O_A_dominant_mode",
        value={"m": m, "n": n, "abs_A": float(A_final[idx])},
        cipher_prediction=list(CIPHER_VOCAB_M_FOR_4D_DOMINANT),
        verdict=verdict,
        note=f"Dominant mode {(m, n)} {'∈' if verdict == 'PASS' else '∉'} cipher vocabulary",
    )


def observable_B_recursive_trinality(ds: nc.Dataset) -> ObservableResult:
    """O_B — Recursive trinality decomposition.

    Cipher prediction: 2 outer macro-modes × 3 inner sub-modes per macro.
    Operational: top-2 m values ≥ 50% energy; within each m, top-3 n values ≥ 60%.
    """
    labels = ds.variables["mode_labels"][:]
    A_final = _modal_amplitude(ds, -1)

    # Aggregate energy by m
    m_values = sorted(set(int(x) for x in labels[:, 0]))
    energy_by_m = {m: 0.0 for m in m_values}
    energy_per_mn = {}
    for i, (m, n) in enumerate(zip(labels[:, 0], labels[:, 1])):
        m, n = int(m), int(n)
        e = float(A_final[i]) ** 2
        energy_by_m[m] += e
        energy_per_mn[(m, n)] = e

    total_e = sum(energy_by_m.values())
    if total_e == 0:
        return ObservableResult(
            name="O_B_recursive_trinality",
            value={"top_2_m_fraction": 0, "top_3_n_per_m": []},
            cipher_prediction="2 outer macro (≥50% energy) × 3 inner sub (≥60% per macro)",
            verdict="FAIL",
            note="Total modal energy is zero",
        )

    # Top 2 m values
    sorted_m = sorted(energy_by_m.items(), key=lambda kv: -kv[1])
    top2_m = sorted_m[:2]
    top2_m_energy = sum(e for _, e in top2_m)
    top2_m_fraction = top2_m_energy / total_e

    # For each top-m, top-3 n fraction
    top_3_n_per_m = []
    for m, m_e in top2_m:
        n_energies = sorted(
            [((m, n), e) for (mm, n), e in energy_per_mn.items() if mm == m],
            key=lambda kv: -kv[1],
        )
        top3_n = sum(e for _, e in n_energies[:3])
        frac = top3_n / m_e if m_e > 0 else 0
        top_3_n_per_m.append({"m": m, "top_3_n_fraction": float(frac)})

    pass_macro = top2_m_fraction >= 0.5
    pass_sub = all(item["top_3_n_fraction"] >= 0.6 for item in top_3_n_per_m)
    verdict = "PASS" if (pass_macro and pass_sub) else "FAIL"

    return ObservableResult(
        name="O_B_recursive_trinality",
        value={
            "top_2_m_fraction": float(top2_m_fraction),
            "top_2_m": [m for m, _ in top2_m],
            "top_3_n_per_m": top_3_n_per_m,
        },
        cipher_prediction="2 outer macro (≥50% energy) × 3 inner sub (≥60% per macro)",
        verdict=verdict,
        note=f"top-2 m frac = {top2_m_fraction:.3f}; per-m top-3 n frac = {[item['top_3_n_fraction'] for item in top_3_n_per_m]}",
    )


def observable_C_f120_rocking(ds: nc.Dataset) -> ObservableResult:
    """O_C — F120 rocking signature.

    Cipher prediction: dominant modal phase TIME-VARIES with periodic
    phase reversal. Operational: phase autocorrelation of the dominant
    mode shows periodic structure at frequency related to drive freq.

    Bug fix 2026-05-25: guard against degenerate amplitudes (where |A|≈0
    makes phase undefined). Only frames with |A| > amplitude floor
    contribute to the phase series; if too few valid frames remain,
    observable returns INDETERMINATE rather than NaN.
    """
    n_frames = len(ds.variables["t"])
    A_t = np.stack([_modal_amplitude(ds, k) for k in range(n_frames)], axis=0)
    # Identify the dominant mode across the whole run (averaged |A|)
    mean_A = A_t.mean(axis=0)
    dom_idx = int(np.argmax(mean_A))

    # Amplitude floor: frames where |A_dom| < AMP_FLOOR have undefined phase
    # (atan2(0,0) returns 0 but is meaningless). Floor = 1% of peak |A| of the
    # dominant mode across the run. If fewer than 3 frames clear the floor,
    # observable is INDETERMINATE.
    # NaN-safe: stored modal_amplitudes frame 0 is NaN; plain .max() poisons the
    # peak and forces every-frame `valid` check to False -> spurious INDETERMINATE.
    dom_amp_series = A_t[:, dom_idx]
    peak_raw = float(np.nanmax(dom_amp_series))
    peak_amp = peak_raw if np.isfinite(peak_raw) else 0.0
    amp_floor = max(peak_amp * 0.01, 1e-15)
    valid_mask = np.isfinite(dom_amp_series) & (dom_amp_series >= amp_floor)
    n_valid = int(valid_mask.sum())

    if n_valid < 3:
        return ObservableResult(
            name="O_C_f120_rocking",
            value={
                "dominant_mode_idx": dom_idx,
                "peak_amplitude": peak_amp,
                "n_valid_frames": n_valid,
                "n_total_frames": n_frames,
            },
            cipher_prediction="Time-varying phase with non-monotonic rocking signature",
            verdict="INDETERMINATE",
            note=f"Too few frames ({n_valid}/{n_frames}) above amplitude floor ({amp_floor:.2e} m) for phase analysis",
        )

    # Get phase time series ONLY for frames where amplitude is meaningful
    valid_indices = np.where(valid_mask)[0]
    phases = np.array([_modal_phase(ds, int(k), dom_idx) for k in valid_indices])
    phase_diffs = np.diff(np.unwrap(phases))

    var_diff = float(np.var(phase_diffs))
    mean_diff = float(np.abs(np.mean(phase_diffs)))

    # Rocking present if phase variance is non-trivial AND not monotonic drift
    rocking = var_diff > 0.01 and mean_diff < 0.5
    verdict = "PASS" if rocking else "FAIL"

    return ObservableResult(
        name="O_C_f120_rocking",
        value={
            "dominant_mode_idx": dom_idx,
            "peak_amplitude": peak_amp,
            "n_valid_frames": n_valid,
            "n_total_frames": n_frames,
            "phase_diff_variance": var_diff,
            "phase_diff_mean_abs": mean_diff,
        },
        cipher_prediction="Time-varying phase with non-monotonic rocking signature",
        verdict=verdict,
        note=f"phase variance={var_diff:.4f}, mean drift={mean_diff:.4f} ({n_valid}/{n_frames} valid frames)",
    )


def observable_D_symmetry_order(ds: nc.Dataset) -> ObservableResult:
    """O_D — Symmetry order of |η|² at final frame.

    Cipher prediction: dominant m ∈ {2, 4, 6} (even, reflecting K=2 outer × trinality).
    Operational: Fourier of |η|² along azimuth at mid-radius.
    """
    eta = ds.variables["eta_field"][-1]   # (n_r, n_theta)
    eta_sq = eta ** 2
    # Pick mid-radius row
    n_r = eta.shape[0]
    mid_r = n_r // 2
    azimuthal = eta_sq[mid_r, :]   # (n_theta,)

    # FFT and find dominant non-zero m
    fft_az = np.fft.fft(azimuthal)
    power = np.abs(fft_az) ** 2
    # Skip DC (k=0); find dominant m
    # The FFT is symmetric for real input; consider m=1 to n_theta/2
    n_theta = eta.shape[1]
    half = n_theta // 2
    m_dom = int(np.argmax(power[1:half + 1]) + 1)

    verdict = "PASS" if m_dom in CIPHER_EVEN_M_VOCAB else "FAIL"
    return ObservableResult(
        name="O_D_symmetry_order",
        value={"dominant_m_symmetry": m_dom, "is_even": (m_dom % 2 == 0)},
        cipher_prediction=list(CIPHER_EVEN_M_VOCAB),
        verdict=verdict,
        note=f"Dominant azimuthal m on |η|² at mid-radius = {m_dom} ({'even' if m_dom % 2 == 0 else 'odd'})",
    )


def observable_E_oam(ds: nc.Dataset) -> ObservableResult:
    """O_E — Radiation OAM ℓ pattern at final frame.

    Cipher prediction: dominant ℓ_OAM = 2 (K=2 outer at 4D).
    Operational: OAM spectrum of the eta field via azimuthal Fourier.
    Without velocity field access in eta_frames.nc, we use the surface
    height's phase-azimuthal-decomposition as a proxy.
    """
    eta = ds.variables["eta_field"][-1]   # (n_r, n_theta)
    # Sum over radius then FFT to get total ℓ spectrum
    eta_az = eta.mean(axis=0)             # (n_theta,)
    fft_az = np.fft.fft(eta_az)
    power = np.abs(fft_az) ** 2
    n_theta = eta.shape[1]
    half = n_theta // 2
    ell_dom = int(np.argmax(power[1:half + 1]) + 1)

    verdict = "PASS" if ell_dom == CIPHER_OAM_PREDICTION else "FAIL"
    return ObservableResult(
        name="O_E_oam_pattern",
        value={"dominant_oam_ell": ell_dom},
        cipher_prediction=CIPHER_OAM_PREDICTION,
        verdict=verdict,
        note=f"Dominant OAM ℓ = {ell_dom} (cipher predicts {CIPHER_OAM_PREDICTION})",
    )


# =============================================================================
# Top-level comparison
# =============================================================================

ALL_OBSERVABLES = [
    observable_A_dominant_mode,
    observable_B_recursive_trinality,
    observable_C_f120_rocking,
    observable_D_symmetry_order,
    observable_E_oam,
]


@dataclass
class VerdictReport:
    """Full verdict report for one eta_frames.nc run."""
    input_nc: str
    n_frames: int
    duration_s: float
    observable_results: list
    pass_count: int
    total_observables: int
    overall_verdict: str
    notes: list = field(default_factory=list)


def evaluate(nc_path: Path) -> VerdictReport:
    """Run all observables against an eta_frames.nc, produce verdict report."""
    ds = nc.Dataset(str(nc_path))
    t_vals = ds.variables["t"][:]
    n_frames = len(t_vals)
    duration_s = float(t_vals[-1]) - float(t_vals[0])

    results = []
    for obs_fn in ALL_OBSERVABLES:
        try:
            r = obs_fn(ds)
        except Exception as exc:
            r = ObservableResult(
                name=obs_fn.__name__,
                value=None,
                cipher_prediction=None,
                verdict="ERROR",
                note=f"Exception during observable: {exc}",
            )
        results.append(r)

    pass_count = sum(1 for r in results if r.verdict == "PASS")
    total = len(results)

    # Overall verdict per pre-reg §2.2 — for a single run
    if pass_count == 5:
        overall = "LOAD-BEARING-PER-RUN (5/5 — needs multi-condition aggregation for cluster verdict)"
    elif pass_count >= 4:
        overall = "PASS-PER-RUN (4/5)"
    elif pass_count >= 3:
        overall = "SOFT-CONSISTENT-PER-RUN (3/5)"
    else:
        overall = "HONEST_NEGATIVE-PER-RUN"

    ds.close()

    return VerdictReport(
        input_nc=str(nc_path),
        n_frames=n_frames,
        duration_s=duration_s,
        observable_results=[asdict(r) for r in results],
        pass_count=pass_count,
        total_observables=total,
        overall_verdict=overall,
    )


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3c — measure cipher observables, emit verdict.")
    ap.add_argument("nc_path", type=Path, help="Path to eta_frames.nc from extract_eta_frames.py")
    ap.add_argument("--output-json", type=Path, default=None,
                    help="Path to write verdict JSON. Defaults to <nc_path>.verdict.json")
    args = ap.parse_args(argv)

    if not args.nc_path.is_file():
        print(f"ERROR: {args.nc_path} not found", file=sys.stderr)
        return 1

    report = evaluate(args.nc_path)
    out_path = args.output_json or args.nc_path.with_suffix(".verdict.json")
    with open(out_path, "w") as f:
        json.dump(asdict(report), f, indent=2, default=str)

    print(f"=== Verdict report ===")
    print(f"  Input:    {report.input_nc}")
    print(f"  Frames:   {report.n_frames} ({report.duration_s:.3f} s duration)")
    print(f"  Pass:     {report.pass_count}/{report.total_observables}")
    print(f"  Overall:  {report.overall_verdict}")
    print()
    for r in report.observable_results:
        marker = "✓" if r["verdict"] == "PASS" else ("✗" if r["verdict"] == "FAIL" else "?")
        print(f"  {marker} {r['name']}: {r['verdict']}")
        print(f"      {r['note']}")
    print()
    print(f"Verdict JSON written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
