#!/bin/bash
# dispatch_dual_regime_volume_sweep.sh — TLT-CYM-DUAL-VOL-001
#
# Serial dual-regime BASILISK sweep WITH internal volume capture.
# Run ONE regime per box (parallel across BOX-1 + BOX-2):
#   BOX-1:  bash dispatch_dual_regime_volume_sweep.sh 3d
#   BOX-2:  bash dispatch_dual_regime_volume_sweep.sh 4d
#
# 5 conditions x 3 seeds = 15 serial runs per regime. Each writes vol-*.bin
# (u.x,u.y,u.z,f on a 128^3 grid) per frame in addition to the eta heightfield.
# SERIAL only — the volume_dump uses plain interpolate() + single-file write.
#
# Pre-reg: audit/test_basilisk_dual_regime_volume_capture_2026_05_29.md
set +e

export BASILISK=/opt/basilisk/src
export PATH=$PATH:$BASILISK
cd /root/basilisk_scripts || exit 2

REGIME="${1:-}"
COMMON_NUM="--dim 3 --duration-s 2.0 --output-dt-s 0.025 --maxlevel 7 --minlevel 4 --out-grid-n 64 --material water --dump-volume --volume-grid-n 128 --run-timeout-s 21600"

# Each entry: run_name|drive-kind|drive-args|seed
if [ "$REGIME" = "3d" ]; then
  GEOM="--R 0.040 --h 0.02316"   # h/R = 0.579, pentagonal / K-nacci regime
  runs=(
    "dual_3d_A_s1|single_freq|--drive-f-hz 10.547 --drive-amp 5.0|1"
    "dual_3d_A_s2|single_freq|--drive-f-hz 10.547 --drive-amp 5.0|2"
    "dual_3d_A_s3|single_freq|--drive-f-hz 10.547 --drive-amp 5.0|3"
    "dual_3d_B_s1|single_freq|--drive-f-hz 13.773 --drive-amp 5.0|1"
    "dual_3d_B_s2|single_freq|--drive-f-hz 13.773 --drive-amp 5.0|2"
    "dual_3d_B_s3|single_freq|--drive-f-hz 13.773 --drive-amp 5.0|3"
    "dual_3d_C_s1|two_freq|--drive-f1-hz 10.547 --drive-amp1 3.0 --drive-f2-hz 17.578 --drive-amp2 3.0|1"
    "dual_3d_C_s2|two_freq|--drive-f1-hz 10.547 --drive-amp1 3.0 --drive-f2-hz 17.578 --drive-amp2 3.0|2"
    "dual_3d_C_s3|two_freq|--drive-f1-hz 10.547 --drive-amp1 3.0 --drive-f2-hz 17.578 --drive-amp2 3.0|3"
    "dual_3d_D_s1|two_freq|--drive-f1-hz 13.773 --drive-amp1 3.0 --drive-f2-hz 22.955 --drive-amp2 3.0|1"
    "dual_3d_D_s2|two_freq|--drive-f1-hz 13.773 --drive-amp1 3.0 --drive-f2-hz 22.955 --drive-amp2 3.0|2"
    "dual_3d_D_s3|two_freq|--drive-f1-hz 13.773 --drive-amp1 3.0 --drive-f2-hz 22.955 --drive-amp2 3.0|3"
    "dual_3d_E_s1|single_freq|--drive-f-hz 16.081 --drive-amp 5.0|1"
    "dual_3d_E_s2|single_freq|--drive-f-hz 16.081 --drive-amp 5.0|2"
    "dual_3d_E_s3|single_freq|--drive-f-hz 16.081 --drive-amp 5.0|3"
  )
elif [ "$REGIME" = "4d" ]; then
  GEOM="--R 0.040 --h 0.020"     # h/R = 0.500, 24-cell / isoclinic regime
  runs=(
    "dual_4d_A_s1|single_freq|--drive-f-hz 8.488 --drive-amp 5.0|1"
    "dual_4d_A_s2|single_freq|--drive-f-hz 8.488 --drive-amp 5.0|2"
    "dual_4d_A_s3|single_freq|--drive-f-hz 8.488 --drive-amp 5.0|3"
    "dual_4d_B_s1|single_freq|--drive-f-hz 16.077 --drive-amp 5.0|1"
    "dual_4d_B_s2|single_freq|--drive-f-hz 16.077 --drive-amp 5.0|2"
    "dual_4d_B_s3|single_freq|--drive-f-hz 16.077 --drive-amp 5.0|3"
    "dual_4d_C_s1|two_freq|--drive-f1-hz 8.488 --drive-amp1 3.0 --drive-f2-hz 12.732 --drive-amp2 3.0|1"
    "dual_4d_C_s2|two_freq|--drive-f1-hz 8.488 --drive-amp1 3.0 --drive-f2-hz 12.732 --drive-amp2 3.0|2"
    "dual_4d_C_s3|two_freq|--drive-f1-hz 8.488 --drive-amp1 3.0 --drive-f2-hz 12.732 --drive-amp2 3.0|3"
    "dual_4d_D_s1|two_freq|--drive-f1-hz 16.077 --drive-amp1 3.0 --drive-f2-hz 24.115 --drive-amp2 3.0|1"
    "dual_4d_D_s2|two_freq|--drive-f1-hz 16.077 --drive-amp1 3.0 --drive-f2-hz 24.115 --drive-amp2 3.0|2"
    "dual_4d_D_s3|two_freq|--drive-f1-hz 16.077 --drive-amp1 3.0 --drive-f2-hz 24.115 --drive-amp2 3.0|3"
    "dual_4d_E_s1|single_freq|--drive-f-hz 17.971 --drive-amp 5.0|1"
    "dual_4d_E_s2|single_freq|--drive-f-hz 17.971 --drive-amp 5.0|2"
    "dual_4d_E_s3|single_freq|--drive-f-hz 17.971 --drive-amp 5.0|3"
  )
else
  echo "Usage: $0 {3d|4d}" >&2
  exit 2
fi

echo "=== SEQ DUAL-REGIME ${REGIME^^} START: $(date -u) ($(hostname)) ===" >&2
for entry in "${runs[@]}"; do
  IFS='|' read -r name kind dargs seed <<< "$entry"
  echo "=== [$(date -u)] launching ${name} (kind=${kind}, seed=${seed}) ===" >&2
  python3 -u run_faraday.py prod-run --run-name "${name}" ${GEOM} ${COMMON_NUM} \
      --seed "${seed}" --drive-kind "${kind}" ${dargs} 2>&1
  echo "=== [$(date -u)] ${name} exited rc=$? ===" >&2
done
echo "=== SEQ DUAL-REGIME ${REGIME^^} DONE: $(date -u) ===" >&2
