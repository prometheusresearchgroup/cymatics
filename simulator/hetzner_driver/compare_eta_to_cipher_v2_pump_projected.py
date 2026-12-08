#!/usr/bin/env python3
"""
compare_eta_to_cipher_v2_pump_projected.py — Phase 3c v2.

Motivation (2026-05-29):
  v1 (compare_eta_to_cipher.py) measured the 5 cipher observables on the FULL
  modal field. On the BASILISK production sweep the m=0 axisymmetric "pump"
  mode (the direct vertical-drive sloshing) carries 57-81% of all modal energy.
  The cipher's structural predictions (small vocab m in {2,3,5,7}, even
  symmetry, recursive 2x3 trinality, OAM l=2) are about the ANGULAR structure
  (m>0). v1 let the pump mode dominate the dominant-mode reads, so O_A and O_C
  measured the cipher against the wrong mode and reported FAIL spuriously.

  v2 projects out the m=0 pump component, then re-reads the 5 observables on
  the structural (m>0) subspace. It reports both the v1 and v2 values so the
  before/after is auditable.

This is a pure adapter; it contains no cipher physics, only measurement.

Pre-reg lineage: tests/test_basilisk_4d_regime_production_2026_05_25.md
Discipline anchors: [Outcome Agnostic], [Let the Data Speak], [Audit Protocol]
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
# Cipher pre-registered predictions (LOCKED — identical to v1)
# =============================================================================

CIPHER_VOCAB_M = {2, 3, 5, 7}
CIPHER_VOCAB_N = {1, 2, 3}
CIPHER_VOCAB_M_FOR_4D_DOMINANT = {(2, 1), (2, 2), (3, 1), (3, 2), (5, 1)}
CIPHER_EVEN_M_VOCAB = {2, 4, 6}
CIPHER_OAM_PREDICTION = 2


@dataclass
class ObservableResult:
    name: str
    value: object
    cipher_prediction: object
    verdict: str
    note: str = ""


# =============================================================================
# Pump projection helpers
# =============================================================================

def _structural_mask(labels: np.ndarray) -> np.ndarray:
    """Boolean mask selecting modes with m > 0 (drops the m=0 axisymmetric pump)."""
    return labels[:, 0].astype(int) > 0


def _modal_amplitude(ds: nc.Dataset, frame_idx: int) -> np.ndarray:
    re = ds.variables["modal_amplitudes_real"][frame_idx]
    im = ds.variables["modal_amplitudes_imag"][frame_idx]
    return np.sqrt(re ** 2 + im ** 2)


def _eta_structural_field(ds: nc.Dataset, frame_idx: int) -> np.ndarray:
    """Surface field with the axisymmetric (m=0) part removed: eta - <eta>_theta(r).

    Subtracting the azimuthal mean at each radius removes exactly the m=0
    Fourier component of the surface, i.e. the pump's contribution to the
    field-based observables (O_D, O_E), before any squaring/nonlinearity.
    """
    eta = np.array(ds.variables["eta_field"][frame_idx])     # (n_r, n_theta)
    return eta - eta.mean(axis=1, keepdims=True)


# =============================================================================
# Observables (pump-projected)
# =============================================================================

def observable_A_dominant_mode(ds: nc.Dataset) -> ObservableResult:
    labels = np.array(ds.variables["mode_labels"][:])
    A_final = _modal_amplitude(ds, -1)
    mask = _structural_mask(labels)

    # v1 reference (full field, includes m=0)
    idx_full = int(np.argmax(A_final))
    m_full, n_full = int(labels[idx_full, 0]), int(labels[idx_full, 1])

    # v2 (structural subspace, m>0)
    struct_idx = np.where(mask)[0]
    j = struct_idx[int(np.argmax(A_final[struct_idx]))]
    m, n = int(labels[j, 0]), int(labels[j, 1])

    verdict = "PASS" if (m, n) in CIPHER_VOCAB_M_FOR_4D_DOMINANT else "FAIL"
    return ObservableResult(
        name="O_A_dominant_mode",
        value={
            "structural_m": m, "structural_n": n, "abs_A": float(A_final[j]),
            "v1_full_field_dominant": {"m": m_full, "n": n_full},
        },
        cipher_prediction=list(CIPHER_VOCAB_M_FOR_4D_DOMINANT),
        verdict=verdict,
        note=(f"Pump-projected dominant mode {(m, n)} "
              f"{'∈' if verdict == 'PASS' else '∉'} cipher vocabulary "
              f"(v1 full-field dominant was {(m_full, n_full)})"),
    )


def observable_B_recursive_trinality(ds: nc.Dataset) -> ObservableResult:
    labels = np.array(ds.variables["mode_labels"][:])
    A_final = _modal_amplitude(ds, -1)
    mask = _structural_mask(labels)

    ms = labels[:, 0].astype(int)
    ns = labels[:, 1].astype(int)
    energy_by_m = {}
    energy_per_mn = {}
    for i in np.where(mask)[0]:
        m, n = int(ms[i]), int(ns[i])
        e = float(A_final[i]) ** 2
        energy_by_m[m] = energy_by_m.get(m, 0.0) + e
        energy_per_mn[(m, n)] = e

    total_e = sum(energy_by_m.values())
    if total_e == 0:
        return ObservableResult(
            name="O_B_recursive_trinality",
            value={"top_2_m_fraction": 0, "top_3_n_per_m": []},
            cipher_prediction="2 outer macro (≥50% of m>0 energy) × 3 inner sub (≥60% per macro)",
            verdict="FAIL", note="Total structural (m>0) energy is zero",
        )

    sorted_m = sorted(energy_by_m.items(), key=lambda kv: -kv[1])
    top2_m = sorted_m[:2]
    top2_m_fraction = sum(e for _, e in top2_m) / total_e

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
            "energy_fraction_by_m": {int(m): float(e / total_e) for m, e in sorted_m},
        },
        cipher_prediction="2 outer macro (≥50% of m>0 energy) × 3 inner sub (≥60% per macro)",
        verdict=verdict,
        note=(f"[m>0 only] top-2 m={[m for m,_ in top2_m]} frac={top2_m_fraction:.3f}; "
              f"per-m top-3 n frac={[round(i['top_3_n_fraction'],3) for i in top_3_n_per_m]}"),
    )


def observable_C_f120_rocking(ds: nc.Dataset) -> ObservableResult:
    labels = np.array(ds.variables["mode_labels"][:])
    mask = _structural_mask(labels)
    struct_idx = np.where(mask)[0]

    n_frames = len(ds.variables["t"])
    re = np.array(ds.variables["modal_amplitudes_real"][:])   # (frames, modes)
    im = np.array(ds.variables["modal_amplitudes_imag"][:])
    A_t = np.sqrt(re ** 2 + im ** 2)

    # Time-averaged dominant STRUCTURAL mode (robust against single-frame spikes)
    mean_A_struct = A_t[:, struct_idx].mean(axis=0)
    dom_idx = int(struct_idx[int(np.argmax(mean_A_struct))])
    m_dom, n_dom = int(labels[dom_idx, 0]), int(labels[dom_idx, 1])

    # NaN-safe: stored modal_amplitudes frame 0 is NaN; plain .max() then poisons
    # peak -> floor -> every-frame valid check is False -> spurious INDETERMINATE.
    # Use nanmax for the peak and explicitly require finite frames in `valid`.
    dom_amp = A_t[:, dom_idx]
    peak_raw = float(np.nanmax(dom_amp))
    peak = peak_raw if np.isfinite(peak_raw) else 0.0
    amp_floor = max(peak * 0.01, 1e-15)
    valid = np.isfinite(dom_amp) & (dom_amp >= amp_floor)
    n_valid = int(valid.sum())

    if n_valid < 3:
        return ObservableResult(
            name="O_C_f120_rocking",
            value={"dominant_structural_mode": [m_dom, n_dom],
                   "n_valid_frames": n_valid, "n_total_frames": n_frames},
            cipher_prediction="Time-varying phase with non-monotonic rocking signature",
            verdict="INDETERMINATE",
            note=f"Too few frames ({n_valid}/{n_frames}) above amplitude floor for phase analysis",
        )

    vi = np.where(valid)[0]
    phases = np.arctan2(im[vi, dom_idx], re[vi, dom_idx])
    phase_diffs = np.diff(np.unwrap(phases))
    var_diff = float(np.var(phase_diffs))
    mean_diff = float(np.abs(np.mean(phase_diffs)))

    rocking = var_diff > 0.01 and mean_diff < 0.5
    verdict = "PASS" if rocking else "FAIL"
    return ObservableResult(
        name="O_C_f120_rocking",
        value={"dominant_structural_mode": [m_dom, n_dom],
               "phase_diff_variance": var_diff, "phase_diff_mean_abs": mean_diff,
               "n_valid_frames": n_valid, "n_total_frames": n_frames},
        cipher_prediction="Time-varying phase with non-monotonic rocking signature",
        verdict=verdict,
        note=(f"[structural mode {(m_dom,n_dom)}] phase var={var_diff:.4f}, "
              f"mean drift={mean_diff:.4f} ({n_valid}/{n_frames} valid)"),
    )


def observable_D_symmetry_order(ds: nc.Dataset) -> ObservableResult:
    eta_struct = _eta_structural_field(ds, -1)          # pump removed
    eta_sq = eta_struct ** 2
    n_r, n_theta = eta_struct.shape
    azimuthal = eta_sq[n_r // 2, :]
    power = np.abs(np.fft.fft(azimuthal)) ** 2
    half = n_theta // 2
    m_dom = int(np.argmax(power[1:half + 1]) + 1)
    verdict = "PASS" if m_dom in CIPHER_EVEN_M_VOCAB else "FAIL"
    return ObservableResult(
        name="O_D_symmetry_order",
        value={"dominant_m_symmetry": m_dom, "is_even": (m_dom % 2 == 0)},
        cipher_prediction=list(CIPHER_EVEN_M_VOCAB),
        verdict=verdict,
        note=f"[pump-removed |η|²] dominant azimuthal m at mid-radius = {m_dom} "
             f"({'even' if m_dom % 2 == 0 else 'odd'})",
    )


def observable_E_oam(ds: nc.Dataset) -> ObservableResult:
    eta_struct = _eta_structural_field(ds, -1)
    eta_az = eta_struct.mean(axis=0)                    # radial-mean θ-profile
    power = np.abs(np.fft.fft(eta_az)) ** 2
    n_theta = eta_struct.shape[1]
    half = n_theta // 2
    ell_dom = int(np.argmax(power[1:half + 1]) + 1)
    verdict = "PASS" if ell_dom == CIPHER_OAM_PREDICTION else "FAIL"
    return ObservableResult(
        name="O_E_oam_pattern",
        value={"dominant_oam_ell": ell_dom},
        cipher_prediction=CIPHER_OAM_PREDICTION,
        verdict=verdict,
        note=f"[pump-removed] dominant OAM ℓ = {ell_dom} (cipher predicts {CIPHER_OAM_PREDICTION})",
    )


ALL_OBSERVABLES = [
    observable_A_dominant_mode,
    observable_B_recursive_trinality,
    observable_C_f120_rocking,
    observable_D_symmetry_order,
    observable_E_oam,
]


@dataclass
class VerdictReport:
    input_nc: str
    n_frames: int
    duration_s: float
    pump_energy_fraction: float
    observable_results: list
    pass_count: int
    total_observables: int
    overall_verdict: str
    projection: str = "pump_projected_m_gt_0"
    notes: list = field(default_factory=list)


def _pump_energy_fraction(ds: nc.Dataset) -> float:
    labels = np.array(ds.variables["mode_labels"][:])
    A_final = _modal_amplitude(ds, -1)
    E = A_final ** 2
    tot = float(E.sum())
    if tot == 0:
        return 0.0
    return float(E[labels[:, 0].astype(int) == 0].sum() / tot)


def evaluate(nc_path: Path) -> VerdictReport:
    ds = nc.Dataset(str(nc_path))
    t_vals = ds.variables["t"][:]
    n_frames = len(t_vals)
    duration_s = float(t_vals[-1]) - float(t_vals[0])
    pump_frac = _pump_energy_fraction(ds)

    results = []
    for obs_fn in ALL_OBSERVABLES:
        try:
            r = obs_fn(ds)
        except Exception as exc:
            r = ObservableResult(obs_fn.__name__, None, None, "ERROR",
                                 f"Exception: {exc}")
        results.append(r)

    pass_count = sum(1 for r in results if r.verdict == "PASS")
    total = len(results)
    if pass_count == 5:
        overall = "LOAD-BEARING-PER-RUN (5/5 — needs multi-condition aggregation)"
    elif pass_count >= 4:
        overall = "PASS-PER-RUN (4/5)"
    elif pass_count >= 3:
        overall = "SOFT-CONSISTENT-PER-RUN (3/5)"
    else:
        overall = "HONEST_NEGATIVE-PER-RUN"
    ds.close()

    return VerdictReport(
        input_nc=str(nc_path), n_frames=n_frames, duration_s=duration_s,
        pump_energy_fraction=pump_frac,
        observable_results=[asdict(r) for r in results],
        pass_count=pass_count, total_observables=total, overall_verdict=overall,
    )


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3c v2 — pump-projected cipher observables.")
    ap.add_argument("nc_path", type=Path)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args(argv)
    if not args.nc_path.is_file():
        print(f"ERROR: {args.nc_path} not found", file=sys.stderr)
        return 1
    report = evaluate(args.nc_path)
    out_path = args.output_json or args.nc_path.with_suffix(".cipher_verdict_v2.json")
    with open(out_path, "w") as f:
        json.dump(asdict(report), f, indent=2, default=str)

    print(f"=== Verdict report (v2 pump-projected) ===")
    print(f"  Input:    {report.input_nc}")
    print(f"  Frames:   {report.n_frames} ({report.duration_s:.3f} s)")
    print(f"  Pump (m=0) energy fraction: {report.pump_energy_fraction:.3f}")
    print(f"  Pass:     {report.pass_count}/{report.total_observables}")
    print(f"  Overall:  {report.overall_verdict}")
    for r in report.observable_results:
        marker = "✓" if r["verdict"] == "PASS" else ("✗" if r["verdict"] == "FAIL" else "?")
        print(f"  {marker} {r['name']}: {r['verdict']}\n      {r['note']}")
    print(f"\nVerdict JSON written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
