#!/usr/bin/env python3
"""
vortex_tracking.py -- First-cut frame-to-frame vortex-core tracking.

Greedy nearest-neighbor association by core centroid in 3D, gated by
sign-of(omega.y) compatibility (same axial-rotation orientation). For each
unmatched candidate in frame t+1 a new track is started. The matcher
exposes M:1 (merge) and 1:N (split) topology so a downstream event log
can be reconstructed.

Output:
  * `tracks`: dict track_id -> list of {frame_idx, t, core} entries.
  * `events`: list of {kind, frame_idx, parents, children} dicts.

This is intentionally simple (Euclidean centroid matching, no Kalman or
velocity prediction). It is a SUFFICIENT first cut; production-grade
tracking with persistent Q-criterion ridge tracing is a follow-up.

CLI:
    python vortex_tracking.py <run_dir> [--q-frac 0.05] [--max-dist FRAC]
                                        [--out tracks.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from read_volume import read_run
    from vortex_cores import detect_cores_run
except ImportError:
    from .read_volume import read_run  # type: ignore
    from .vortex_cores import detect_cores_run  # type: ignore


__all__ = ["track_cores", "build_tracks"]


def _distance(a: list[float], b: list[float]) -> float:
    return float(np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2))


def track_cores(
    per_frame: list[dict], *, max_dist: float,
) -> tuple[dict, list[dict]]:
    """Greedy nearest-neighbor matching of cores across consecutive frames.

    Parameters
    ----------
    per_frame : list of detect_cores_frame results, one per time step.
    max_dist : maximum centroid distance (physical units) for a match.

    Returns
    -------
    tracks : {track_id: [entry,...]} where entry = {frame_idx, t, core}.
    events : list of {kind, frame_idx, parents, children}.
    """
    next_track_id = 0

    def _new_track_id() -> int:
        nonlocal next_track_id
        tid = next_track_id
        next_track_id += 1
        return tid

    # Local per-frame mapping: track_id -> core index in that frame.
    tracks: dict[int, list[dict]] = {}
    events: list[dict] = []

    # Frame 0: seed every core as a new track.
    if not per_frame:
        return tracks, events
    prev_assignments: dict[int, int] = {}  # core_index -> track_id (frame 0)
    f0 = per_frame[0]
    for i, c in enumerate(f0["cores"]):
        tid = _new_track_id()
        prev_assignments[i] = tid
        tracks[tid] = [{
            "frame_idx": int(f0["frame_idx"]),
            "t_seconds": float(f0["t_seconds"]),
            "core": c,
        }]

    for t in range(1, len(per_frame)):
        prev_frame = per_frame[t - 1]
        cur_frame = per_frame[t]
        prev_cores = prev_frame["cores"]
        cur_cores = cur_frame["cores"]

        # All candidate (prev_idx, cur_idx, dist) within distance + sign-compat.
        candidates: list[tuple[int, int, float]] = []
        for pi, pc in enumerate(prev_cores):
            for ci, cc in enumerate(cur_cores):
                if pc["sign_omega_y"] != cc["sign_omega_y"]:
                    # Allow if either is 0 (no preferred axis).
                    if pc["sign_omega_y"] != 0 and cc["sign_omega_y"] != 0:
                        continue
                d = _distance(pc["centroid_xyz"], cc["centroid_xyz"])
                if d <= max_dist:
                    candidates.append((pi, ci, d))
        candidates.sort(key=lambda x: x[2])

        # Greedy injective assignment.
        prev_taken: set[int] = set()
        cur_taken: set[int] = set()
        # Also collect M:1 / 1:N relationships before enforcing injection,
        # so we can label events.
        from collections import defaultdict
        prev_to_cur = defaultdict(list)
        cur_to_prev = defaultdict(list)
        for pi, ci, d in candidates:
            prev_to_cur[pi].append((ci, d))
            cur_to_prev[ci].append((pi, d))
        # Sort each fan so nearest is first.
        for k in prev_to_cur: prev_to_cur[k].sort(key=lambda x: x[1])
        for k in cur_to_prev: cur_to_prev[k].sort(key=lambda x: x[1])

        # Greedy 1:1 match by ascending distance.
        match_p_to_c: dict[int, int] = {}
        for pi, ci, d in candidates:
            if pi in prev_taken or ci in cur_taken:
                continue
            match_p_to_c[pi] = ci
            prev_taken.add(pi)
            cur_taken.add(ci)

        cur_assignments: dict[int, int] = {}
        # Propagate matched tracks.
        for pi, ci in match_p_to_c.items():
            tid = prev_assignments.get(pi)
            if tid is None:
                tid = _new_track_id()
            cur_assignments[ci] = tid
            tracks.setdefault(tid, []).append({
                "frame_idx": int(cur_frame["frame_idx"]),
                "t_seconds": float(cur_frame["t_seconds"]),
                "core": cur_cores[ci],
            })

        # Unmatched current cores -> new tracks (births).
        for ci, cc in enumerate(cur_cores):
            if ci in cur_assignments:
                continue
            tid = _new_track_id()
            cur_assignments[ci] = tid
            tracks[tid] = [{
                "frame_idx": int(cur_frame["frame_idx"]),
                "t_seconds": float(cur_frame["t_seconds"]),
                "core": cc,
            }]
            # Detect split: this current core had candidates from a prev core
            # whose nearest greedy pick was taken elsewhere.
            parents_with_link = [pi for (pi, d) in cur_to_prev.get(ci, [])]
            if parents_with_link:
                # If any parent already matched to a different current core,
                # this is a candidate split.
                parents_already_matched = [pi for pi in parents_with_link
                                           if pi in match_p_to_c
                                           and match_p_to_c[pi] != ci]
                if parents_already_matched:
                    events.append({
                        "kind": "split",
                        "frame_idx": int(cur_frame["frame_idx"]),
                        "t_seconds": float(cur_frame["t_seconds"]),
                        "parent_track_ids": [prev_assignments.get(pi) for pi in parents_already_matched],
                        "child_track_id": tid,
                    })

        # Detect merges: any prev core with no current match but with all its
        # nearest current candidates taken by other prev cores.
        for pi, pc in enumerate(prev_cores):
            if pi in match_p_to_c:
                continue
            fan = prev_to_cur.get(pi, [])
            if not fan:
                # True death; nothing to log here.
                continue
            taken_by_others = [(ci, d) for (ci, d) in fan
                               if ci in match_p_to_c.values()]
            if taken_by_others:
                # The closest current core that prev-pi wanted is now held
                # by some other prev. Treat as merge of pi into that current.
                ci_target = taken_by_others[0][0]
                merged_into_tid = cur_assignments.get(ci_target)
                source_tid = prev_assignments.get(pi)
                events.append({
                    "kind": "merge",
                    "frame_idx": int(cur_frame["frame_idx"]),
                    "t_seconds": float(cur_frame["t_seconds"]),
                    "parent_track_ids": [source_tid, prev_assignments.get(
                        [pi2 for pi2, ci2 in match_p_to_c.items()
                         if ci2 == ci_target][0])],
                    "child_track_id": merged_into_tid,
                })

        prev_assignments = cur_assignments

    return tracks, events


def build_tracks(run, *, q_frac: float = 0.05, q_abs: float = 0.0,
                 min_cells: int = 4, max_dist_frac: float = 0.25,
                 verbose: bool = False) -> dict:
    """End-to-end: detect cores then match.

    max_dist_frac: fraction of vessel radius R to use as the matching radius.
    """
    per_frame = detect_cores_run(run, q_frac=q_frac, q_abs=q_abs,
                                 min_cells=min_cells, verbose=verbose)
    R = float(run.grid["x_max"])  # vessel half-width (R)
    max_dist = max_dist_frac * R
    tracks, events = track_cores(per_frame, max_dist=max_dist)
    return {
        "per_frame": per_frame,
        "tracks": tracks,
        "events": events,
        "max_dist_phys": max_dist,
        "max_dist_frac_of_R": max_dist_frac,
    }


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Frame-to-frame vortex tracking (first-cut).")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--q-frac", type=float, default=0.05)
    ap.add_argument("--q-abs", type=float, default=0.0)
    ap.add_argument("--min-cells", type=int, default=4)
    ap.add_argument("--max-dist-frac", type=float, default=0.25,
                    help="match cutoff as a fraction of R (default 0.25 = R/4).")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    run = read_run(args.run_dir, verbose=args.verbose)
    result = build_tracks(run, q_frac=args.q_frac, q_abs=args.q_abs,
                          min_cells=args.min_cells,
                          max_dist_frac=args.max_dist_frac,
                          verbose=args.verbose)
    tracks = result["tracks"]
    events = result["events"]

    print(f"tracks: {len(tracks)}  events: {len(events)}")
    for ev in events[:10]:
        print(f"  EVENT {ev['kind']} @ frame {ev['frame_idx']} "
              f"parents={ev.get('parent_track_ids')} child={ev.get('child_track_id')}")
    n_show = min(5, len(tracks))
    for tid in list(tracks.keys())[:n_show]:
        entries = tracks[tid]
        print(f"  track {tid}: len={len(entries)} "
              f"frames=[{entries[0]['frame_idx']}..{entries[-1]['frame_idx']}]")

    if args.out:
        # JSON-friendly tracks dict
        out = {
            "tracks": {str(tid): tr for tid, tr in tracks.items()},
            "events": events,
            "max_dist_phys": result["max_dist_phys"],
            "max_dist_frac_of_R": result["max_dist_frac_of_R"],
            "per_frame": result["per_frame"],
        }
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
