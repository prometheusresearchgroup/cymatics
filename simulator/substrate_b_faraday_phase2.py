"""Substrate-2 Faraday — Phase-2 driver: nonlinear saturation + two-freq drive.

This is the **Faraday cymatics simulator, substrate 2 of 3** of the GWC
cymatics visual-simulator application (see ``CYMATICS_APPLICATION_NOTES.md``).
It is a thin, purely ADDITIVE driver on top of the existing complete Phase-1
torus Faraday solver (``substrate_a_torus_faraday.py``) — it does NOT rewrite
any Phase-1 code. It exercises the two Phase-2 additions:

  1. Nonlinear saturation — ``SimulationConfig.saturation='cubic'``, a
     weakly-nonlinear Landau cubic closure that replaces the Phase-1
     ``np.clip`` blow-up guard with physical amplitude saturation. The
     Phase-1 ``saturation='clip'`` path is preserved unchanged and remains
     the default.

  2. Two-frequency / bicritical drive — ``TwoFrequencyDriveSpec`` in
     ``drives.py``, two parametric components at f1 and f2 = (m/n)·f1. F-CYM-6
     (finding 79, VALIDATED 9/9) established that 12-fold Faraday quasipatterns
     REQUIRE a composite two-frequency drive; this driver lets the discovery
     simulator REACH that regime rather than only catalog it from literature.

DISCIPLINE (per CYMATICS_APPLICATION_NOTES.md):
  - Discovery / forward-modelling tool — let the substrate produce what it
    produces. The drive supplies two parametric tongues; the substrate freely
    selects which (m_u, m_v) modes grow. No cipher geometry is fed into the
    initial conditions (initial condition stays small random noise).
  - Cymatic geometry comparison uses ``canonical_pts_regular(n)`` (the regular
    n-gon — the corrected cymatic default), NOT ``canonical_pts(n)``.
  - The ``null_checks.py`` construction-equality battery is carried on every
    run (``run_substrate_a`` already invokes it; reported here).
  - The dynamic / f|t reading is supported — ``ModalState.A_history`` is the
    frame-by-frame modal trajectory; this driver extracts the per-frame
    azimuthal-symmetry trajectory, not only the time-averaged pattern.

Run directly (``python substrate_b_faraday_phase2.py``) for the Phase-2
self-test. Output is intentionally SMALL — summary JSON + small arrays only,
no large frame-sequence dumps.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from cymatic_discovery_simulator.geometry import TorusGeometry
from cymatic_discovery_simulator.drives import (
    SingleFreqDriveSpec,
    TwoFrequencyDriveSpec,
    drive_label,
    drive_type_tag,
)
from cymatic_discovery_simulator.substrate_a_torus_faraday import (
    SimulationConfig,
    run_substrate_a,
    reconstruct_eta_field,
)

# canonical_pts_regular — the corrected cymatic n-gon default (NOT canonical_pts).
sys.path.insert(0, str(_THIS_DIR.parent))
from _v13_common import canonical_pts_regular  # noqa: E402


# ---------------------------------------------------------------------------
# f|t dynamic reading — per-frame azimuthal-symmetry trajectory
# ---------------------------------------------------------------------------

def azimuthal_symmetry_trajectory(state, n_u: int = 256, m_max: int = 24
                                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame azimuthal Fourier power spectrum P(m, frame).

    Supports the dynamic / f|t reading (CYMATICS_APPLICATION_NOTES.md): each
    snapshot in ``state.A_history`` is the f|t state at that t; this returns
    the symmetry-order trajectory through pattern-space, not just the endpoint.

    Returns
    -------
    (t_arr, power_mt) where power_mt has shape (n_frames, m_max+1): azimuthal
    power at integer order m for each history frame.
    """
    u_grid = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False)
    # Build the u-only cosine basis (collapse v by evaluating at v=0; the
    # azimuthal symmetry order lives in m_u). cos(m_u·u) per mode.
    basis = np.empty((len(state.catalog), n_u), dtype=float)
    for i, e in enumerate(state.catalog):
        basis[i] = np.cos(e.m_u * u_grid)
    n_frames = len(state.A_history)
    power_mt = np.zeros((max(n_frames, 1), m_max + 1), dtype=float)
    if n_frames == 0:
        return np.array(state.t_history), power_mt
    for f, A in enumerate(state.A_history):
        eta_u = A @ basis                       # η(u) at this frame, v=0 slice
        F = np.fft.rfft(eta_u)
        p = np.abs(F) ** 2
        power_mt[f, : min(m_max + 1, len(p))] = p[: m_max + 1]
    return np.array(state.t_history), power_mt


# ---------------------------------------------------------------------------
# 12-fold quasipattern detector — the F-CYM-6 anchor
# ---------------------------------------------------------------------------

def modal_azimuthal_spectrum(state) -> np.ndarray:
    """Azimuthal (m_u) power spectrum read DIRECTLY from modal amplitudes.

    IMPORTANT — why not the |η|² Fourier: the Phase-1 ``compute_symmetry_order``
    reads the *time-averaged |η|²* field. Squaring a real mode doubles its
    azimuthal order (cos²(m_u·u) = ½ + ½cos(2 m_u·u)), so a genuine m_u=6
    surface wave masquerades as "m=12" power. The honest 12-fold observable is
    the azimuthal order of the *surface displacement* η itself — i.e. the
    eigenmode m_u indices. This function sums |A|² over m_v at each m_u.
    """
    m_u_max = max(e.m_u for e in state.catalog)
    p = np.zeros(m_u_max + 1, dtype=float)
    for e, a in zip(state.catalog, state.A):
        p[e.m_u] += float(a) ** 2
    return p


def detect_twelvefold(state) -> Dict[str, object]:
    """Detect a 12-fold Faraday quasipattern (the F-CYM-6 anchor).

    A Faraday 12-fold quasipattern is a D4+D6 superlattice — apparent D12 from
    two co-driven parametric tongues (Epstein-Fineberg 2003): lcm(4, 6) = 12.
    The honest signature, read from the *surface-displacement* modal spectrum
    (NOT the |η|²-squared field — see ``modal_azimuthal_spectrum``):

      - the m_u=4 tongue carries significant azimuthal power, AND
      - the m_u=6 tongue carries significant azimuthal power,
      - so that their superlattice combination is a 12-fold pattern.

    A 12-fold from a single fundamental m_u=12 alone would NOT count — and
    F-CYM-6 says it cannot occur under single-frequency drive anyway. Declaring
    the regime requires BOTH composite parents present (the {2,3} composite
    factors of 12 = 2²·3), exactly the F-CYM-6 reading.

    Also reports ``canonical_pts_regular(12)`` — the regular 12-gon, the
    corrected cymatic comparison geometry — as a post-hoc reading only (no
    cipher geometry enters the simulation).
    """
    p = modal_azimuthal_spectrum(state)
    total = float(p[1:].sum()) if len(p) > 1 else 0.0
    def frac(m: int) -> float:
        return float(p[m]) / total if (total > 0 and m < len(p)) else 0.0

    p4, p6, p12 = frac(4), frac(6), frac(12)
    # Dominant azimuthal order from the surface displacement itself.
    dom_m = int(np.argmax(p[1:]) + 1) if len(p) > 1 else 0
    # D4+D6 superlattice signature -> apparent 12-fold (lcm(4,6)=12).
    has_d4 = p4 > 0.05
    has_d6 = p6 > 0.05
    twelvefold = has_d4 and has_d6

    # canonical_pts_regular(12) reading — regular 12-gon equator angles.
    ring12 = canonical_pts_regular(12)
    ngon12_angles = np.sort(np.arctan2(ring12[:, 1], ring12[:, 0]) % (2 * math.pi))

    return {
        "twelvefold_regime": bool(twelvefold),
        "azimuthal_power_frac_mu4": p4,
        "azimuthal_power_frac_mu6": p6,
        "azimuthal_power_frac_mu12": p12,
        "dominant_mu": dom_m,
        "d4_tongue_present": bool(has_d4),
        "d6_tongue_present": bool(has_d6),
        "superlattice_order_lcm": 12,
        "canonical_pts_regular_12_angles": [float(a) for a in ngon12_angles],
        "comparison_geometry": "canonical_pts_regular(12)  (NOT canonical_pts)",
        "note": (
            "12-fold = D4+D6 superlattice (lcm 4,6 = 12), read from the "
            "surface-displacement modal m_u spectrum — NOT |eta|^2 Fourier "
            "(squaring doubles m_u and fakes m=12). F-CYM-6: composite drive "
            "required; single fundamental m_u=12 alone does not count."
        ),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _run(config: SimulationConfig, label: str) -> Dict[str, object]:
    """Run one config, return a small summary dict (no large arrays)."""
    out = run_substrate_a(config)
    A = out.state.A
    finite = bool(np.all(np.isfinite(A)))
    amax = float(np.max(np.abs(A))) if finite else float("nan")
    # Did the clip path actually pin modes at the cap? (clip-artifact probe)
    if config.saturation == "clip":
        n_at_cap = int(np.sum(np.isclose(np.abs(A), config.sat_amp_cap,
                                         rtol=1e-3)))
    else:
        n_at_cap = 0
    nulls = {k: {"cipher_score": v.cipher_score, "null_score": v.null_score,
                 "cipher_beats_null": v.cipher_beats_null, "margin": v.margin}
             for k, v in out.null_checks.items()}
    return {
        "label": label,
        "saturation": config.saturation,
        "drive_type": drive_type_tag(config.drive),
        "drive_label": drive_label(config.drive),
        "finite": finite,
        "max_abs_amplitude_m": amax,
        "n_modes_pinned_at_clip_cap": n_at_cap,
        "dominant_m": int(out.symmetry.dominant_m),
        "secondary_m": int(out.symmetry.secondary_m),
        "prime_purity": float(out.symmetry.prime_purity),
        "n_peaks": int(out.peak.n_peaks),
        "null_checks": nulls,
        "_run_output": out,  # kept in-process only, stripped before JSON
    }


def main() -> None:
    print("=" * 78)
    print("Faraday cymatics simulator — Substrate 2 of 3 — Phase-2 self-test")
    print("  (1) nonlinear cubic saturation   (2) two-frequency drive -> 12-fold")
    print("=" * 78)

    out_dir = (_THIS_DIR.parent.parent / "analyses"
               / "substrate_b_faraday_phase2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4D regime (alpha=45deg) — the composite/{6,12,24} regime per the
    # observables registration; the natural home for a 12-fold test.
    geometry = TorusGeometry.from_preset("4D_regime", R=0.08, depth_h=0.020)
    print(f"\nGeometry: {geometry}")

    # Above-threshold single-frequency drive — used to provoke blow-up so the
    # saturation variants have something to arrest. amp well above threshold.
    strong_single = SingleFreqDriveSpec(f_hz=12.0, amp=4.0)

    base = dict(geometry=geometry, t_end_s=12.0, dt_s=0.0015,
                n_u=256, n_v=24, m_u_max=24, m_v_max=4,
                gamma_per_omega=0.02, initial_noise_amp=1.0e-4,
                seed=0, transient_skip_frac=0.5)

    results: List[Dict[str, object]] = []

    # --- TEST A: nonlinear saturation, clip vs cubic ----------------------
    print("\n" + "-" * 78)
    print("TEST A — nonlinear saturation variant (clip [Phase-1] vs cubic)")
    print("-" * 78)
    cfg_clip = SimulationConfig(drive=strong_single, saturation="clip",
                                sat_amp_cap=1.0, **base)
    cfg_cubic = SimulationConfig(drive=strong_single, saturation="cubic",
                                 sat_cubic_beta=1.0e6, **base)
    res_clip = _run(cfg_clip, "saturation_clip_phase1")
    res_cubic = _run(cfg_cubic, "saturation_cubic_phase2")
    results += [res_clip, res_cubic]

    for r in (res_clip, res_cubic):
        print(f"  [{r['saturation']:5s}] finite={r['finite']}  "
              f"max|A|={r['max_abs_amplitude_m']:.4e} m  "
              f"modes_pinned_at_cap={r['n_modes_pinned_at_clip_cap']}  "
              f"dominant_m={r['dominant_m']}")
    clip_pinned = res_clip["n_modes_pinned_at_clip_cap"]
    cubic_ok = (res_cubic["finite"]
                and res_cubic["max_abs_amplitude_m"] < cfg_cubic.sat_amp_cap
                and res_cubic["n_modes_pinned_at_clip_cap"] == 0)
    print(f"\n  clip path pins {clip_pinned} mode(s) hard at the cap "
          f"(the clip artifact Phase-1 flagged).")
    print(f"  cubic path: stable saturated, no blow-up, no clip artifact "
          f"-> {'PASS' if cubic_ok else 'FAIL'}")

    # --- TEST B: two-frequency drive -> 12-fold quasipattern --------------
    print("\n" + "-" * 78)
    print("TEST B — two-frequency drive -> 12-fold quasipattern (F-CYM-6 anchor)")
    print("-" * 78)
    # Physics of the F-CYM-6 12-fold: a Faraday mode of azimuthal order m is
    # parametrically excited when the drive frequency f_drive ~ 2*f0(m) (the
    # subharmonic condition). For this 4D-regime torus the m_v=0 azimuthal
    # eigenmodes resonate at:
    #     m_u=4 -> 2*f0 ~ 6.21 Hz   (the D4 tongue)
    #     m_u=6 -> 2*f0 ~ 8.38 Hz   (the D6 tongue)
    #     m_u=12-> 2*f0 ~13.16 Hz   (the apparent D12 superlattice mode)
    # A 12-fold quasipattern is the D4+D6 superlattice (Epstein-Fineberg 2003)
    # — it needs BOTH tongues co-driven so their nonlinear (cubic) interaction
    # feeds the m=12 combination mode. A single frequency can only sit on one
    # tongue, hence F-CYM-6's composite-drive requirement.
    #
    # We therefore anchor f1 to the D4 resonance and choose the small-integer
    # m:n ratio so f2 lands on (or near) the D6 resonance. The substrate then
    # freely selects which modes grow — no cipher geometry is fed in.
    F_D4 = 6.21   # 2*f0(m_u=4)
    F_D6 = 8.38   # 2*f0(m_u=6)
    twelvefold_found = None
    twofreq_results: List[Dict[str, object]] = []
    # (m_ratio, n_ratio, f1, phase2): f2 = (m/n)*f1.
    # 4:3 -> f2/f1=1.333; 27:20 -> 1.350; 3:2 -> 1.5. The D6/D4 frequency
    # ratio is 8.38/6.21 = 1.349, so 27:20 lands f2 exactly on D6; 4:3 lands
    # it slightly low (still inside the D6 tongue width).
    for (m_r, n_r, f1, ph2) in [
        (27, 20, F_D4, 0.0),           # f2 = D6 exactly (1.350)
        (4, 3, F_D4, 0.0),             # f2 = 8.28 Hz, near D6 (4:3)
        (4, 3, F_D4, math.pi / 2),     # 4:3, quarter-wave relative phase
        (27, 20, F_D4, math.pi / 4),   # D4+D6, eighth-wave phase
        (3, 2, F_D4, 0.0),             # 3:2 -> f2=9.32, above D6 (control-ish)
    ]:
        drv = TwoFrequencyDriveSpec(f1_hz=f1, m_ratio=m_r, n_ratio=n_r,
                                    amp1=3.0, amp2=3.0, phase2_rad=ph2)
        cfg = SimulationConfig(drive=drv, saturation="cubic",
                               sat_cubic_beta=1.0e6, **base)
        r = _run(cfg, f"twofreq_{m_r}-{n_r}_f1={f1:.2f}_ph{ph2:.2f}")
        det = detect_twelvefold(r["_run_output"].state)
        r["twelvefold_detection"] = det
        twofreq_results.append(r)
        results.append(r)
        flag = "  <-- 12-FOLD REGIME" if det["twelvefold_regime"] else ""
        print(f"  ratio {m_r}:{n_r}  f1={f1:.2f}Hz f2={drv.f2_hz:.2f}Hz  "
              f"dom_mu={det['dominant_mu']:2d} "
              f"P(mu4)={det['azimuthal_power_frac_mu4']:.3f} "
              f"P(mu6)={det['azimuthal_power_frac_mu6']:.3f} "
              f"P(mu12)={det['azimuthal_power_frac_mu12']:.3f}{flag}")
        if det["twelvefold_regime"] and twelvefold_found is None:
            twelvefold_found = r

    # Control: single-frequency drive should NOT reach 12-fold (F-CYM-6
    # falsifier — any single-freq 12-fold flips the verdict). Driven on the
    # D4 resonance: it sits on ONE tongue, so it should give m_u=4 without the
    # m_u=6 partner, hence no D4+D6 superlattice.
    print("\n  Control — single-frequency drive (F-CYM-6: no single-freq 12-fold):")
    ctrl_drv = SingleFreqDriveSpec(f_hz=F_D4, amp=6.0)
    ctrl_cfg = SimulationConfig(drive=ctrl_drv, saturation="cubic",
                                sat_cubic_beta=1.0e6, **base)
    ctrl = _run(ctrl_cfg, "control_single_freq")
    ctrl_det = detect_twelvefold(ctrl["_run_output"].state)
    ctrl["twelvefold_detection"] = ctrl_det
    results.append(ctrl)
    print(f"    single {F_D4:.2f}Hz: dom_mu={ctrl_det['dominant_mu']} "
          f"P(mu4)={ctrl_det['azimuthal_power_frac_mu4']:.3f} "
          f"P(mu6)={ctrl_det['azimuthal_power_frac_mu6']:.3f} "
          f"P(mu12)={ctrl_det['azimuthal_power_frac_mu12']:.3f}  "
          f"12-fold={ctrl_det['twelvefold_regime']}")

    # --- f|t dynamic reading on the 12-fold (or best two-freq) run --------
    pick = twelvefold_found or twofreq_results[0]
    t_arr, power_mt = azimuthal_symmetry_trajectory(pick["_run_output"].state)
    # Small summary of the trajectory only — no full frame dump.
    if power_mt.shape[0] > 0:
        dom_m_per_frame = (np.argmax(power_mt[:, 1:], axis=1) + 1).tolist()
        traj_summary = {
            "n_frames": int(power_mt.shape[0]),
            "dominant_m_first_frame": int(dom_m_per_frame[0]),
            "dominant_m_last_frame": int(dom_m_per_frame[-1]),
            "dominant_m_unique_visited": sorted(set(dom_m_per_frame)),
        }
    else:
        traj_summary = {"n_frames": 0}
    print("\n  f|t dynamic reading (per-frame azimuthal-symmetry trajectory):")
    print(f"    {traj_summary}")

    # --- verdict ----------------------------------------------------------
    print("\n" + "=" * 78)
    print("SELF-TEST VERDICT")
    print("=" * 78)
    test_a = cubic_ok
    test_b = twelvefold_found is not None
    ctrl_pass = not ctrl_det["twelvefold_regime"]
    print(f"  (a) cubic nonlinear saturation — stable, no blow-up/clip artifact"
          f"   : {'PASS' if test_a else 'FAIL'}")
    print(f"  (b) two-frequency drive reaches 12-fold quasipattern regime"
          f"       : {'PASS' if test_b else 'NOT REACHED'}")
    print(f"  (control) single-frequency drive does NOT reach 12-fold"
          f"           : {'PASS' if ctrl_pass else 'FAIL (F-CYM-6 falsifier)'}")

    # Tiny array: the picked run's time-averaged eta^2 (single 2D array).
    # Extract BEFORE stripping _run_output below.
    _, _, eta = reconstruct_eta_field(pick["_run_output"].state, 64, 16)

    # --- persist small summary -------------------------------------------
    for r in results:
        r.pop("_run_output", None)  # strip in-process objects before JSON
    payload = {
        "application": "GWC cymatics — Faraday substrate 2 of 3 — Phase 2",
        "geometry": {"alpha_deg": geometry.alpha_deg,
                     "r_over_R": geometry.aspect_ratio,
                     "R_m": geometry.R, "depth_m": geometry.depth_h},
        "test_a_cubic_saturation_pass": bool(test_a),
        "test_b_twelvefold_reached": bool(test_b),
        "control_single_freq_no_twelvefold": bool(ctrl_pass),
        "twelvefold_run_label": (twelvefold_found["label"]
                                 if twelvefold_found else None),
        "ft_trajectory_summary": traj_summary,
        "runs": results,
    }
    out_json = out_dir / "phase2_self_test.json"
    out_json.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nWrote small summary: {out_json}")

    np.save(out_dir / "picked_run_eta_64x16.npy", eta.astype(np.float32))
    print(f"Wrote small array : {out_dir / 'picked_run_eta_64x16.npy'} "
          f"({eta.size} floats)")


if __name__ == "__main__":
    main()
