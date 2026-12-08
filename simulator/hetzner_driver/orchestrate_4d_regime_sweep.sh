#!/usr/bin/env bash
# orchestrate_4d_regime_sweep.sh
#
# Dispatches the 4D-regime production sweep across BOX-1 (8 cores) and
# BOX-2 (16 cores) per the locked pre-reg config in
# tests/test_basilisk_4d_regime_production_2026_05_25.md §1.2.
#
# Usage:
#   ./orchestrate_4d_regime_sweep.sh dispatch    # Launch all 15 runs on both boxes
#   ./orchestrate_4d_regime_sweep.sh status      # Poll progress on both boxes
#   ./orchestrate_4d_regime_sweep.sh collect     # Pull completed run dirs to local
#   ./orchestrate_4d_regime_sweep.sh analyze     # Run Phase 3b extractor + 3c comparison
#   ./orchestrate_4d_regime_sweep.sh kill        # Abort all sweep processes on both boxes
#
# Pre-reg: tests/test_basilisk_4d_regime_production_2026_05_25.md
# Build date: 2026-05-25

set -euo pipefail

BOX1="root@5.78.189.153"
BOX2="root@<BOX2_IP>"
SCRIPT_LOCAL_DIR="/root/rhetroiluso/prometheus_research_group/geometric_wave_compute/scripts/basilisk_driver"
SCRIPT_REMOTE_DIR="/root/basilisk_scripts"
OUTPUT_LOCAL_DIR="/root/basilisk_4d_regime_results"
SWEEP_LOG="${OUTPUT_LOCAL_DIR}/sweep_dispatch.log"

# 5 drive conditions x 3 seeds = 15 runs
# Format: condition_id|box|drive_kind|drive_args...|seed
# Drive frequencies computed via compute_eigenfreqs.py --R 0.04 --h 0.02
# (free-surface gravity-capillary dispersion for water disk at R=4cm, h=2cm).
# Faraday parametric resonance at 2*omega_natural.
#
#   Condition A: tuned to (m=2, n=1) eigenmode  -> f_Faraday = 8.488 Hz
#   Condition B: tuned to (m=3, n=2) eigenmode  -> f_Faraday = 16.077 Hz
#   Condition C: composite Edwards-Fauve 3:2    -> f1=8.488, f2=12.732 Hz
#   Condition D: composite 3:2 at higher freq   -> f1=16.077, f2=24.115 Hz
#   Condition E: tuned to (m=4, n=2) eigenmode  -> f_Faraday = 17.971 Hz
declare -a RUNS=(
  "A_s1|BOX1|single_freq|--drive-f-hz 8.488  --drive-amp 5.0|1"
  "A_s2|BOX1|single_freq|--drive-f-hz 8.488  --drive-amp 5.0|2"
  "A_s3|BOX1|single_freq|--drive-f-hz 8.488  --drive-amp 5.0|3"
  "B_s1|BOX1|single_freq|--drive-f-hz 16.077 --drive-amp 5.0|1"
  "B_s2|BOX1|single_freq|--drive-f-hz 16.077 --drive-amp 5.0|2"
  "B_s3|BOX1|single_freq|--drive-f-hz 16.077 --drive-amp 5.0|3"
  "C_s1|BOX2|two_freq|--drive-f1-hz 8.488  --drive-amp1 3.0 --drive-f2-hz 12.732 --drive-amp2 3.0|1"
  "C_s2|BOX2|two_freq|--drive-f1-hz 8.488  --drive-amp1 3.0 --drive-f2-hz 12.732 --drive-amp2 3.0|2"
  "C_s3|BOX2|two_freq|--drive-f1-hz 8.488  --drive-amp1 3.0 --drive-f2-hz 12.732 --drive-amp2 3.0|3"
  "D_s1|BOX2|two_freq|--drive-f1-hz 16.077 --drive-amp1 3.0 --drive-f2-hz 24.115 --drive-amp2 3.0|1"
  "D_s2|BOX2|two_freq|--drive-f1-hz 16.077 --drive-amp1 3.0 --drive-f2-hz 24.115 --drive-amp2 3.0|2"
  "D_s3|BOX2|two_freq|--drive-f1-hz 16.077 --drive-amp1 3.0 --drive-f2-hz 24.115 --drive-amp2 3.0|3"
  "E_s1|BOX2|single_freq|--drive-f-hz 17.971 --drive-amp 5.0|1"
  "E_s2|BOX2|single_freq|--drive-f-hz 17.971 --drive-amp 5.0|2"
  "E_s3|BOX2|single_freq|--drive-f-hz 17.971 --drive-amp 5.0|3"
)

COMMON_PARAMS="--R 0.040 --h 0.020 --dim 3 --duration-s 2.0 --output-dt-s 0.025 --maxlevel 7 --minlevel 4 --out-grid-n 64 --material water"


mkdir -p "${OUTPUT_LOCAL_DIR}"

_box_host() {
  case "$1" in
    BOX1) echo "${BOX1}";;
    BOX2) echo "${BOX2}";;
    *)    echo "ERROR: unknown box '$1'" >&2; exit 2;;
  esac
}

_sync_scripts() {
  local box_label="$1"
  local host
  host=$(_box_host "${box_label}")
  echo "[${box_label}] syncing driver scripts to ${host}:${SCRIPT_REMOTE_DIR}/"
  ssh "${host}" "mkdir -p ${SCRIPT_REMOTE_DIR}" </dev/null
  scp -q "${SCRIPT_LOCAL_DIR}/run_faraday.py" \
         "${SCRIPT_LOCAL_DIR}/extract_eta_frames.py" \
         "${SCRIPT_LOCAL_DIR}/compare_eta_to_cipher.py" \
         "${host}:${SCRIPT_REMOTE_DIR}/" </dev/null
}

_dispatch_one() {
  local condition_id="$1"
  local box_label="$2"
  local drive_kind="$3"
  local drive_args="$4"
  local seed="$5"
  local host
  host=$(_box_host "${box_label}")
  local run_name="4d_regime_${condition_id}"
  local remote_log="/root/basilisk_runs/${run_name}.dispatch.log"

  echo "[${box_label}] dispatching ${run_name} (seed=${seed})"
  ssh "${host}" \
    "cd ${SCRIPT_REMOTE_DIR} && nohup python3 run_faraday.py prod-run \
       --run-name '${run_name}' \
       ${COMMON_PARAMS} \
       --seed ${seed} \
       --drive-kind ${drive_kind} \
       ${drive_args} \
       > '${remote_log}' 2>&1 & echo \"PID \$! on ${box_label} for ${run_name}\"" </dev/null
}


cmd_dispatch() {
  echo "=== Dispatching 4D-regime sweep ===" | tee -a "${SWEEP_LOG}"
  date | tee -a "${SWEEP_LOG}"
  _sync_scripts BOX1
  _sync_scripts BOX2
  for entry in "${RUNS[@]}"; do
    IFS='|' read -r condition_id box_label drive_kind drive_args seed <<< "${entry}"
    _dispatch_one "${condition_id}" "${box_label}" "${drive_kind}" "${drive_args}" "${seed}" | tee -a "${SWEEP_LOG}"
  done
  echo "=== Dispatch complete ===" | tee -a "${SWEEP_LOG}"
  echo "Use './orchestrate_4d_regime_sweep.sh status' to poll progress."
}

cmd_status() {
  echo "=== Status check ==="
  for box_label in BOX1 BOX2; do
    local host
    host=$(_box_host "${box_label}")
    echo ""
    echo "--- ${box_label} (${host}) ---"
    ssh "${host}" 'ps -ef | grep -E "(qcc|faraday|run_faraday)" | grep -v grep | wc -l | xargs -I{} echo "  Active processes: {}"; ls /root/basilisk_runs/ 2>/dev/null | grep -E "4d_regime_" | sort | wc -l | xargs -I{} echo "  Run dirs created: {}"; for d in /root/basilisk_runs/4d_regime_*; do
      [ -d "$d" ] || continue
      name=$(basename "$d")
      manifest="$d/manifest.json"
      if [ -f "$manifest" ]; then
        run_ok=$(python3 -c "import json; m=json.load(open(\"$manifest\")); print(m.get(\"run\",{}).get(\"ok\",\"?\"))" 2>/dev/null || echo "no")
        n_dumps=$(ls "$d"/out-*.dat 2>/dev/null | wc -l)
        echo "    ${name}: run_ok=${run_ok} dumps=${n_dumps}"
      else
        n_dumps=$(ls "$d"/out-*.dat 2>/dev/null | wc -l)
        echo "    ${name}: in-progress, dumps=${n_dumps}"
      fi
    done' </dev/null
  done
}

cmd_collect() {
  echo "=== Collecting results from both boxes ==="
  mkdir -p "${OUTPUT_LOCAL_DIR}/raw"
  for box_label in BOX1 BOX2; do
    local host
    host=$(_box_host "${box_label}")
    echo "Pulling from ${box_label}..."
    rsync -avz --partial \
      "${host}:/root/basilisk_runs/4d_regime_*/" \
      "${OUTPUT_LOCAL_DIR}/raw/${box_label,,}/" 2>&1 | tail -10
  done
  echo "=== Collection complete ==="
}

cmd_analyze() {
  echo "=== Running Phase 3b extractor + 3c comparison on all collected runs ==="
  mkdir -p "${OUTPUT_LOCAL_DIR}/extracted"
  for run_dir in "${OUTPUT_LOCAL_DIR}"/raw/*/4d_regime_*; do
    [ -d "${run_dir}" ] || continue
    local run_name
    run_name=$(basename "${run_dir}")
    local nc_out="${OUTPUT_LOCAL_DIR}/extracted/${run_name}_eta_frames.nc"
    echo "  ${run_name} -> ${nc_out}"
    python3 "${SCRIPT_LOCAL_DIR}/extract_eta_frames.py" \
      "${run_dir}" \
      "${nc_out}" \
      --input-mode heights \
      --file-glob 'out-*.dat' \
      --R 0.040 --h 0.020 \
      --dt-frame-s 0.025 \
      --validation-case "4d_regime_${run_name}" \
      --n-r 64 --n-theta 128 \
      --m-max 7 --n-max 7 \
      2>&1 | tail -5
    python3 "${SCRIPT_LOCAL_DIR}/compare_eta_to_cipher.py" \
      "${nc_out}" \
      --output-json "${OUTPUT_LOCAL_DIR}/extracted/${run_name}_verdict.json" \
      2>&1 | tail -10
  done
  python3 -c "
import json, glob
from pathlib import Path
files = sorted(glob.glob('${OUTPUT_LOCAL_DIR}/extracted/*_verdict.json'))
print(f'\\n=== AGGREGATE VERDICT — {len(files)} runs ===')
for vf in files:
    with open(vf) as f:
        r = json.load(f)
    name = Path(vf).stem.replace('_verdict','')
    p = r['pass_count']
    t = r['total_observables']
    v = r['overall_verdict']
    print(f'  {name}: {p}/{t} — {v}')
"
}

cmd_kill() {
  echo "=== Killing sweep processes on both boxes ==="
  for box_label in BOX1 BOX2; do
    local host
    host=$(_box_host "${box_label}")
    echo "Stopping ${box_label}..."
    ssh "${host}" 'pkill -f run_faraday.py 2>/dev/null; pkill -f faraday$ 2>/dev/null; echo killed' </dev/null
  done
}


case "${1:-help}" in
  dispatch) cmd_dispatch ;;
  status)   cmd_status ;;
  collect)  cmd_collect ;;
  analyze)  cmd_analyze ;;
  kill)     cmd_kill ;;
  help|*)
    echo "Usage: $0 {dispatch|status|collect|analyze|kill}"
    echo ""
    echo "  dispatch  — Launch all 15 production runs across BOX-1 and BOX-2."
    echo "  status    — Poll progress on both boxes."
    echo "  collect   — Pull completed run dirs to ${OUTPUT_LOCAL_DIR}/raw/"
    echo "  analyze   — Run Phase 3b extractor + 3c comparison; emit verdict reports."
    echo "  kill      — Abort all sweep processes on both boxes."
    exit 0
    ;;
esac
