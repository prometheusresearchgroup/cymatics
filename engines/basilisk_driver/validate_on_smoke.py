#!/usr/bin/env python3
"""
validate_on_smoke.py -- End-to-end smoke-bed validation for the volume pipeline.

Pulls a small volume_dump dataset to /root/smoke_vol_test_pulled/, then
exercises modules 1..5 (read_volume -> derived fields -> vortex cores
-> tracking -> cipher overlay) and prints per-stage diagnostics.

Source priority:
  1. --run-dir LOCAL path : use as-is (no rsync).
  2. --remote spec        : rsync `<remote>:<remote_path>/` -> local.
  3. Spec default         : rsync BOX-2 /root/basilisk_runs/smoke_vol_test/.
  4. Fallback             : if the smoke dir does not exist remotely, pull
                            the first few `vol-NNNNN.bin` of the running
                            production run (read-only; non-disturbing).

At smoke conditions (5 frames, 32^3 grid, low maxlevel) we EXPECT few or
no real vortices to form. The pipeline must run without exception and
produce plausible output -- the verdict is "pipeline-OK" + observation,
not "cipher pass/fail".
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Local imports (script lives next to its modules).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_volume import read_run  # noqa: E402
from volume_derived_fields import compute_all  # noqa: E402
from vortex_cores import detect_cores_run  # noqa: E402
from vortex_tracking import track_cores  # noqa: E402
from cipher_overlay_volume import cipher_read_volume  # noqa: E402


DEFAULT_LOCAL = Path("/root/smoke_vol_test_pulled")
SPEC_REMOTE = "root@<BOX2_IP>:/root/basilisk_runs/smoke_vol_test/"
FALLBACK_REMOTE = "root@<BOX2_IP>:/root/basilisk_runs/dual_4d_A_s1/"
FALLBACK_LOCAL = Path("/root/dual_4d_A_s1_smoke_slice")


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.run(cmd, check=check)


def _remote_exists(remote: str) -> bool:
    """remote is `host:path/`; returns True if path/vol_meta.txt exists."""
    if ":" not in remote:
        return False
    host, path = remote.split(":", 1)
    rc = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no",
         host, f"test -f {shlex.quote(path.rstrip('/') + '/vol_meta.txt')}"],
        check=False,
    ).returncode
    return rc == 0


def _rsync(remote: str, local: Path) -> None:
    local.mkdir(parents=True, exist_ok=True)
    _run(["rsync", "-avz",
          "-e", "ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10",
          remote, str(local) + "/"])


def _scp_slice(remote_host_path: str, local: Path, n_frames: int) -> None:
    """Pull vol_meta.txt + vol_times.dat + the first N vol-*.bin files only."""
    host, path = remote_host_path.split(":", 1)
    path = path.rstrip("/")
    local.mkdir(parents=True, exist_ok=True)
    # meta + times
    _run(["scp", "-o", "StrictHostKeyChecking=no",
          f"{host}:{path}/vol_meta.txt", str(local / "vol_meta.txt")])
    _run(["scp", "-o", "StrictHostKeyChecking=no",
          f"{host}:{path}/vol_times.dat", str(local / "vol_times.dat")])
    for i in range(n_frames):
        src = f"{host}:{path}/vol-{i:05d}.bin"
        dst = local / f"vol-{i:05d}.bin"
        rc = subprocess.run(
            ["scp", "-o", "StrictHostKeyChecking=no", src, str(dst)],
            check=False,
        ).returncode
        if rc != 0:
            print(f"(no vol-{i:05d}.bin yet; stopping pull at {i} frames)")
            break
    # Trim vol_times.dat to only the frames we actually pulled.
    have = sorted(int(p.stem.split("-", 1)[1]) for p in local.glob("vol-*.bin"))
    if have:
        rows = []
        with open(local / "vol_times.dat") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                idx = int(ln.split()[0])
                if idx in set(have):
                    rows.append(ln)
        (local / "vol_times.dat").write_text("\n".join(rows) + "\n")


def _ensure_data(args: argparse.Namespace) -> Path:
    """Resolve a local run dir to test against."""
    if args.run_dir:
        p = Path(args.run_dir)
        if not (p / "vol_meta.txt").exists():
            raise SystemExit(f"--run-dir {p} lacks vol_meta.txt")
        return p

    # Try the spec remote first (smoke_vol_test/).
    if _remote_exists(SPEC_REMOTE):
        _rsync(SPEC_REMOTE, DEFAULT_LOCAL)
        return DEFAULT_LOCAL
    print(f"[validate_on_smoke] spec remote {SPEC_REMOTE} not present -- "
          "falling back to a slice of the running production run.")
    # Fallback: pull a few frames of the live run (read-only).
    if not _remote_exists(FALLBACK_REMOTE):
        raise SystemExit(
            f"neither spec ({SPEC_REMOTE}) nor fallback ({FALLBACK_REMOTE}) "
            "is reachable; provide --run-dir manually."
        )
    if not (FALLBACK_LOCAL / "vol_meta.txt").exists():
        _scp_slice(FALLBACK_REMOTE, FALLBACK_LOCAL, n_frames=args.fallback_frames)
    else:
        print(f"[validate_on_smoke] reusing cached fallback at {FALLBACK_LOCAL}")
    return FALLBACK_LOCAL


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="End-to-end smoke validation for the volume pipeline."
    )
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="local run dir (skips rsync).")
    ap.add_argument("--regime", choices=["3d", "4d", "none"], default="4d",
                    help="regime for the cipher overlay verdict (default 4d).")
    ap.add_argument("--q-frac", type=float, default=0.05)
    ap.add_argument("--min-cells", type=int, default=4)
    ap.add_argument("--fallback-frames", type=int, default=3,
                    help="how many frames to pull in the fallback path.")
    ap.add_argument("--no-lambda2", action="store_true",
                    help="skip lambda_2 in the derived-fields summary.")
    args = ap.parse_args(argv)

    run_dir = _ensure_data(args)
    print(f"\n=== Pipeline validation against {run_dir} ===\n")

    # Module 1: read_volume
    run = read_run(run_dir, verbose=True)
    n = run.n
    print(f"[Module 1 read_volume] OK: shape={run.data.shape}, n={n}, "
          f"T={run.T}, dx={run.grid['dx']:.3e}")

    # Module 2: derived fields, frame-by-frame summary
    print("\n[Module 2 volume_derived_fields]")
    dx, dy, dz = run.grid["dx"], run.grid["dy"], run.grid["dz"]
    derived_records = []
    for ti in range(run.T):
        d = compute_all(run.ux(ti), run.uy(ti), run.uz(ti), run.f(ti),
                        dx, dy, dz, lambda2=not args.no_lambda2)
        mag = np.sqrt(np.einsum("...i,...i->...", d.omega, d.omega))
        liq = d.liquid_mask
        n_qpos = int((d.Q[liq] > 0).sum()) if liq.any() else 0
        print(
            f"  t={ti:02d}  liq={int(liq.sum()):d}  "
            f"|om|_max={mag.max():.3e}  |om|_rms={np.sqrt((mag**2).mean()):.3e}  "
            f"Q range=[{d.Q.min():+.3e},{d.Q.max():+.3e}] "
            f"Q>0_in_liq={n_qpos}  H_total={d.H_total:+.3e}"
        )
        derived_records.append(d)

    # Module 3: vortex_cores
    print("\n[Module 3 vortex_cores]")
    per_frame = detect_cores_run(run, q_frac=args.q_frac,
                                 min_cells=args.min_cells, verbose=False)
    total_cores = 0
    for fr in per_frame:
        n_c = len(fr["cores"])
        total_cores += n_c
        print(f"  frame {fr['frame_idx']:>3d}  Q_thr={fr['q_threshold']:.3e}  "
              f"comps={fr['n_components']:>3d}  cores={n_c:>3d}  "
              f"liq={fr['liquid_cells']:>6d}")
    print(f"  total cores across all frames: {total_cores}")

    # Module 4: vortex_tracking
    print("\n[Module 4 vortex_tracking]")
    R = float(run.grid["x_max"])
    tracks, events = track_cores(per_frame, max_dist=0.25 * R)
    print(f"  tracks: {len(tracks)}  events: {len(events)}")
    for ev in events[:5]:
        print(f"    EVENT {ev['kind']} @ frame {ev['frame_idx']} "
              f"parents={ev.get('parent_track_ids')} "
              f"child={ev.get('child_track_id')}")
    for tid, entries in list(tracks.items())[:5]:
        print(f"    track {tid}: len={len(entries)} "
              f"frames={[e['frame_idx'] for e in entries]}")

    # Module 5: cipher_overlay_volume
    print("\n[Module 5 cipher_overlay_volume]")
    rd = cipher_read_volume(per_frame, regime=args.regime)
    print(f"  regime={rd['regime']} vocab={rd['regime_vocab']}")
    print(f"  m_dom_aggregate={rd['m_dom_aggregate']} "
          f"m_dom_mode_per_frame={rd['m_dom_mode_per_frame']}")
    print(f"  per_frame_m_dom_hist={rd['per_frame_m_dom_hist']}")
    print(f"  VERDICT: {rd['verdict']}")

    print("\n=== SMOKE PIPELINE OK ===")
    print("(All five modules ran end-to-end without exception. "
          "Numbers reflect smoke data; production runs will populate cores.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
