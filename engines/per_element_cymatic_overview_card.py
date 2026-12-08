#!/usr/bin/env python3
"""
per_element_cymatic_overview_card.py — Build per-element overview card PNG
that compares cymatic observations to cipher predictions.

For each element folder /elements/<Z:03d>_<sym>/, reads:
  - summary.json (cipher: filled_subshells + cipher_harmonics_union)
  - cymatics/substrate_a_2d_torus/summary.json (per-freq dominant_m_u, oam, ngon)
  - cymatics/substrate_b_faraday_composite/summary.json
  - cymatics/substrate_c_liquid_disk/summary.json (if present)
  - cymatics/substrate_a_2d_torus/frames/f00_*_slide_015.png  (mid-cascade still)
  - cymatics/substrate_b_faraday_composite/frames/f00_*_frame_0120.png
  - cymatics/substrate_c_liquid_disk/frames/f00_*_frame_0120.png

Writes:
  <element>/cymatic_overview_card.png — single overview PNG

Cipher prediction rule (from summary.json sources):
  s -> {2}, p -> {2,3}, d -> {5}, f -> {7}

Cymatic→cipher verdict per (substrate, freq):
  - Get the shell for that freq via signatures CSV shell_list
  - Predicted m_u = cipher_harmonics for that shell
  - Observed m_u from cymatic summary.json
  - MATCH ✓ if observed ∈ predicted ∪ {predicted±1}
  - PARTIAL ~ if observed ∈ {predicted±1} but not in predicted
  - MISS ✗ otherwise

Usage:
  # one element
  python3 per_element_cymatic_overview_card.py --only-Z 6
  # all 118 elements
  python3 per_element_cymatic_overview_card.py --all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import matplotlib.image as mpimg

ELEMENTS_ROOT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/elements")
SIG_CSV = Path("/root/cymatic_runner/per_element_signatures.csv")
SIG_CSV_ALT = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.csv")
SIG_JSON = Path("/root/rhetroiluso/Time Ledger Theory/Cipher/v13/analyses/cipher_element_toroidal_signature/per_element_signatures.json")

# Cipher toroidal eigenmode rule: m_u = 2ℓ+1 per shell ℓ
# (s→1, p→3, d→5, f→7). This is the load-bearing prediction for cymatic drive.
SHELL_TO_MU = {"s": 1, "p": 3, "d": 5, "f": 7}

SUBSTRATES = [
    ("substrate_a_2d_torus", "A: 2D torus"),
    ("substrate_b_faraday_composite", "B: Faraday 3:2"),
    ("substrate_c_liquid_disk", "C: liquid disk"),
]


def load_signatures(json_path: Path) -> dict[int, dict]:
    """Load structured per-element signatures with mode-level freq→m_u mapping."""
    with json_path.open() as f:
        d = json.load(f)
    rows = {}
    for elem in d["elements"]:
        Z = int(elem["Z"])
        # Build freq → (m_u, shell_letters) lookup
        freq_to_predict: dict[float, dict] = {}
        for m in elem["modes"]:
            fhz = m["f_drive_Hz"]
            entry = freq_to_predict.setdefault(fhz, {"m_u": m["m_u"], "shells": set(), "blocks": set()})
            entry["shells"].add(m["shell"])
            entry["blocks"].add(m["block"])
        elem["freq_to_predict"] = freq_to_predict
        elem["freqs"] = elem["unique_drive_freqs_Hz"]
        rows[Z] = elem
    return rows


def predict_for_freq(elem_sig: dict, fhz: float) -> dict:
    """Return {m_u, shells, blocks} dict for a given drive freq, or {} if unknown."""
    return elem_sig.get("freq_to_predict", {}).get(fhz, {})


def score_verdict(observed: Optional[int], predicted_m_u_int: Optional[int]) -> str:
    if observed is None or predicted_m_u_int is None:
        return "?"
    if observed == predicted_m_u_int:
        return "✓"
    if abs(observed - predicted_m_u_int) == 1:
        return "~"
    return "✗"


def color_for_verdict(v: str) -> str:
    return {"✓": "#28a745", "~": "#ffc107", "✗": "#dc3545", "?": "#6c757d"}[v]


def load_cipher_summary(element_dir: Path) -> dict:
    p = element_dir / "summary.json"
    if not p.exists():
        return {}
    with p.open() as f:
        return json.load(f)


def load_substrate_summary(element_dir: Path, substrate_dir_name: str) -> Optional[dict]:
    p = element_dir / "cymatics" / substrate_dir_name / "summary.json"
    if not p.exists():
        return None
    with p.open() as f:
        return json.load(f)


def find_thumbnail_frame(element_dir: Path, substrate_dir_name: str) -> Optional[Path]:
    """Find a representative late-run frame from substrate's frames/ dir.

    For substrate B/C animations (240 frames @ 24fps), frame ~200 captures
    a mode-locked state. For substrate A slide cascades (30 frames), the
    last frame is a stable snapshot.
    """
    frames_dir = element_dir / "cymatics" / substrate_dir_name / "frames"
    if not frames_dir.exists():
        return None
    pngs = sorted(frames_dir.glob("f00_*.png"))
    if not pngs:
        return None
    # ~80% through for animations; last-25% for cascades. Picks index 0.80*len.
    return pngs[int(len(pngs) * 0.85)]


def render_card(Z: int, sig_rows: dict, out_path: Optional[Path] = None) -> Optional[Path]:
    elem_sig = sig_rows.get(Z)
    if not elem_sig:
        return None
    symbol = elem_sig["symbol"]
    folder_name = f"{Z:03d}_{symbol}"
    element_dir = ELEMENTS_ROOT / folder_name
    if not element_dir.exists():
        return None

    cipher = load_cipher_summary(element_dir)
    sub_data = {s: load_substrate_summary(element_dir, s) for s, _ in SUBSTRATES}

    freqs = elem_sig["freqs"]
    name = cipher.get("name", symbol)
    # Pre-compute predicted m_u for each freq (one per freq, well-defined)
    predicted_per_freq = [predict_for_freq(elem_sig, fhz) for fhz in freqs]
    predicted_m_us = sorted({p["m_u"] for p in predicted_per_freq if "m_u" in p})
    # Count distinct geometric mode signatures (m_u, m_v pairs) cipher exposes for this Z
    distinct_modes = set()
    for m in elem_sig.get("modes", []):
        distinct_modes.add((m["m_u"], m["m_v"]))

    fig = plt.figure(figsize=(14, 10), facecolor="white")
    gs = GridSpec(4, 6, figure=fig, height_ratios=[0.6, 1.0, 2.5, 1.4],
                  hspace=0.4, wspace=0.5)

    # Header
    ax_h = fig.add_subplot(gs[0, :])
    ax_h.axis("off")
    ax_h.text(0.005, 0.5,
              f"Z = {Z}   {symbol}   {name}",
              fontsize=22, fontweight="bold", va="center", transform=ax_h.transAxes)
    ax_h.text(0.005, 0.05,
              f"{len(freqs)} drive freqs   |   {len(distinct_modes)} distinct (m_u, m_v) modes from cipher",
              fontsize=11, va="center", color="#444", transform=ax_h.transAxes)
    ax_h.text(0.74, 0.5,
              f"cipher m_u set: {predicted_m_us}",
              fontsize=11, color="#0070d8", va="center", transform=ax_h.transAxes,
              bbox=dict(boxstyle="round,pad=0.4", facecolor="#e8f1ff", edgecolor="#b3d0ff"))

    # Cipher mode catalog strip — distinct (m_u, m_v) pairs cipher exposes for this Z
    ax_p = fig.add_subplot(gs[1, :])
    ax_p.axis("off")
    ax_p.text(0.005, 0.95, "Cipher mode catalog — distinct (m_u, m_v) pairs",
              fontsize=12, fontweight="bold", transform=ax_p.transAxes)
    mode_cells = sorted(distinct_modes)
    n_cells = len(mode_cells) if mode_cells else 1
    cell_w = 0.9 / n_cells
    label_fontsize = 14 if n_cells <= 7 else (11 if n_cells <= 11 else 9)
    for i, (m_u, m_v) in enumerate(mode_cells):
        x = 0.05 + i * cell_w
        rect = Rectangle((x, 0.15), cell_w * 0.9, 0.55, transform=ax_p.transAxes,
                         facecolor="#f8f9fa", edgecolor="#888")
        ax_p.add_patch(rect)
        ax_p.text(x + cell_w * 0.45, 0.43, f"m_u={m_u}, m_v={m_v}",
                  fontsize=label_fontsize, fontweight="bold",
                  ha="center", va="center", transform=ax_p.transAxes,
                  color="#0070d8")

    # Cymatic observation grid
    ax_g = fig.add_subplot(gs[2, :])
    ax_g.axis("off")
    ax_g.text(0.005, 0.97, "Cymatic observations — dominant m_u / OAM / arrangement",
              fontsize=12, fontweight="bold", transform=ax_g.transAxes)

    n_freqs = len(freqs)
    grid_x0, grid_y0 = 0.18, 0.05
    grid_w, grid_h = 0.78, 0.78
    cell_w_g = grid_w / max(n_freqs, 1)
    cell_h_g = grid_h / 3.5

    # column headers — drive freq + cipher predicted m_u (no shell labels)
    for i, fhz in enumerate(freqs):
        x = grid_x0 + i * cell_w_g
        pred = predicted_per_freq[i]
        m_u_pred = pred.get("m_u")
        ax_g.text(x + cell_w_g / 2, grid_y0 + 3 * cell_h_g + 0.025,
                  f"{fhz:.2f} Hz", fontsize=10, ha="center", transform=ax_g.transAxes,
                  fontweight="bold")
        ax_g.text(x + cell_w_g / 2, grid_y0 + 3 * cell_h_g - 0.015,
                  f"cipher m_u={m_u_pred}" if m_u_pred is not None else "(unknown)",
                  fontsize=9, ha="center", transform=ax_g.transAxes, color="#0070d8")

    # row labels (substrates)
    for r_idx, (sd, label) in enumerate(SUBSTRATES):
        ax_g.text(grid_x0 - 0.01, grid_y0 + (2 - r_idx) * cell_h_g + cell_h_g / 2,
                  label, fontsize=10, ha="right", va="center", transform=ax_g.transAxes,
                  fontweight="bold")

    # cells
    for r_idx, (sd, label) in enumerate(SUBSTRATES):
        sub = sub_data.get(sd)
        if sub is None:
            # missing substrate
            for i in range(n_freqs):
                x = grid_x0 + i * cell_w_g
                y = grid_y0 + (2 - r_idx) * cell_h_g
                rect = Rectangle((x, y), cell_w_g * 0.95, cell_h_g * 0.9,
                                 transform=ax_g.transAxes,
                                 facecolor="#eeeeee", edgecolor="#ccc")
                ax_g.add_patch(rect)
                ax_g.text(x + cell_w_g / 2, y + cell_h_g / 2,
                          "no data", fontsize=8, ha="center", va="center",
                          color="#888", transform=ax_g.transAxes)
            continue
        per_freq = sub.get("per_freq_results", [])
        for i in range(n_freqs):
            x = grid_x0 + i * cell_w_g
            y = grid_y0 + (2 - r_idx) * cell_h_g
            row = per_freq[i] if i < len(per_freq) else {}
            # Substrate A+B use "dominant_m_u"; substrate C uses "dominant_m".
            obs_m = row.get("dominant_m_u", row.get("dominant_m"))
            oam = row.get("dominant_oam_l", row.get("n_modes_active"))
            arr = row.get("peak_arrangement", "—")
            pred = predicted_per_freq[i]
            predicted_int = pred.get("m_u") if pred else None
            verdict = score_verdict(obs_m, predicted_int)
            color = color_for_verdict(verdict)
            rect = Rectangle((x, y), cell_w_g * 0.95, cell_h_g * 0.9,
                             transform=ax_g.transAxes,
                             facecolor=color + "40", edgecolor=color)
            ax_g.add_patch(rect)
            obs_txt = f"m={obs_m}" if obs_m is not None else "m=?"
            ax_g.text(x + cell_w_g * 0.45, y + cell_h_g * 0.62, obs_txt,
                      fontsize=11, ha="center", transform=ax_g.transAxes,
                      fontweight="bold")
            ax_g.text(x + cell_w_g * 0.45, y + cell_h_g * 0.40,
                      f"oam={oam}", fontsize=8, ha="center", transform=ax_g.transAxes,
                      color="#555")
            ax_g.text(x + cell_w_g * 0.45, y + cell_h_g * 0.20,
                      arr if arr else "?", fontsize=7, ha="center",
                      transform=ax_g.transAxes, color="#666")
            ax_g.text(x + cell_w_g * 0.92, y + cell_h_g * 0.82, verdict,
                      fontsize=14, ha="right", va="top", transform=ax_g.transAxes,
                      color=color, fontweight="bold")

    # Thumbnails row
    ax_thumb_labels = fig.add_subplot(gs[3, :])
    ax_thumb_labels.axis("off")
    ax_thumb_labels.text(0.005, 0.97, "Representative frames (freq idx 0)",
                          fontsize=12, fontweight="bold",
                          transform=ax_thumb_labels.transAxes)

    for ti, (sd, label) in enumerate(SUBSTRATES):
        ax_t = fig.add_subplot(gs[3, ti * 2:ti * 2 + 2])
        thumb = find_thumbnail_frame(element_dir, sd)
        if thumb and thumb.exists():
            img = mpimg.imread(str(thumb))
            ax_t.imshow(img)
            ax_t.set_title(label, fontsize=9)
        else:
            ax_t.text(0.5, 0.5, f"{label}\n(no frames)", ha="center", va="center",
                      transform=ax_t.transAxes, color="#888")
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for spine in ax_t.spines.values():
            spine.set_edgecolor("#ccc")

    # Verdict legend
    fig.text(0.99, 0.01, "✓ = match in cipher harmonics    ~ = ±1 of predicted    ✗ = miss",
             fontsize=9, ha="right", color="#444")

    if out_path is None:
        out_path = element_dir / "cymatic_overview_card.png"
    fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--only-Z", type=int, help="Render card for this Z only.")
    g.add_argument("--all", action="store_true", help="Render all 118 cards.")
    g.add_argument("--range", nargs=2, type=int, metavar=("Z_LO", "Z_HI"),
                   help="Range of Z to render (inclusive).")
    p.add_argument("--sig-json", type=Path, default=SIG_JSON,
                   help="Override path to per_element_signatures.json.")
    args = p.parse_args()

    if not args.sig_json.exists():
        print(f"ERROR: signatures JSON not found at {args.sig_json}", file=sys.stderr)
        return 2
    sig_rows = load_signatures(args.sig_json)

    if args.only_Z is not None:
        zs = [args.only_Z]
    elif args.range:
        zs = list(range(args.range[0], args.range[1] + 1))
    else:
        zs = sorted(sig_rows.keys())

    n_ok = 0
    for Z in zs:
        try:
            out = render_card(Z, sig_rows)
            if out:
                print(f"  ✓ Z={Z:3d}  {sig_rows[Z]['symbol']:>3s}  -> {out}")
                n_ok += 1
            else:
                print(f"  ✗ Z={Z:3d}  skipped (missing element data)")
        except Exception as exc:
            print(f"  ✗ Z={Z:3d}  failed: {exc}", file=sys.stderr)
    print(f"\n{n_ok} / {len(zs)} cards rendered.")
    return 0 if n_ok == len(zs) else 1


if __name__ == "__main__":
    sys.exit(main())
