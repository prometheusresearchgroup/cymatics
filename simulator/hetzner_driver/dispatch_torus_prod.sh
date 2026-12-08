#!/bin/bash
# dispatch_torus_prod.sh — TLT-CYM-TORUS-PROD-001
# Serial two-phase torus production sweep (one regime per box, parallel):
#   BOX-2: bash dispatch_torus_prod.sh 4d   (R=0.020,   drives 8.488/16.077/17.971)
#   BOX-1: bash dispatch_torus_prod.sh 3d   (R=0.02316, drives 10.547/13.773/16.081)
# 3 drives x 3 seeds = 9 runs/regime. Same drives as the box runs (controlled
# geometry comparison). SERIAL (volume dump is single-process). Pre-reg:
# audit/test_torus_twophase_production_2026_06_19.md
set +e
export BASILISK=/opt/basilisk/src
export PATH=$PATH:$BASILISK
cd /root/basilisk_scripts || exit 2

REGIME="${1:-}"
if [ ! -x t2p_prod ]; then
  echo "compiling t2p_prod (ml7)..." >&2
  qcc -O2 -D_GNU_SOURCE -DDURATION=2.0 -DLEVEL=7 -DVOL_GRID_N=64 torus_twophase.c -o t2p_prod -lm || exit 3
fi

if [ "$REGIME" = "4d" ]; then
  R=0.020;    drives=(8.488 16.077 17.971); labels=(A B E)
elif [ "$REGIME" = "3d" ]; then
  R=0.02316;  drives=(10.547 13.773 16.081); labels=(A B E)
else
  echo "usage: $0 {3d|4d}" >&2; exit 2
fi

OUT=/root/basilisk_runs
LOG=$OUT/torus_${REGIME}_sweep.log
mkdir -p "$OUT"
echo "=== TORUS ${REGIME^^} SWEEP START $(date -u) ($(hostname)) ===" > "$LOG"
for i in "${!drives[@]}"; do
  f="${drives[$i]}"; lab="${labels[$i]}"
  for s in 1 2 3; do
    name="torus_${REGIME}_${lab}_s${s}"
    d="$OUT/$name"; mkdir -p "$d"; cd "$d" || continue
    echo "--- [$(date -u)] $name (r=$R f=$f seed=$s) ---" >> "$LOG"
    timeout 21600 /root/basilisk_scripts/t2p_prod "$R" "$f" "$s" >> "$LOG" 2>&1
    echo "    rc=$? frames=$(ls vol-*.bin 2>/dev/null | wc -l) $(date -u)" >> "$LOG"
    cd /root/basilisk_scripts
  done
done
echo "=== TORUS ${REGIME^^} SWEEP DONE $(date -u) ===" >> "$LOG"
