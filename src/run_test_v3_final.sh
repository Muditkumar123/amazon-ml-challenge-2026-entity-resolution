#!/usr/bin/env bash
# DEC-041: HYB-FULL-V3 test submission (after test_hybrid ce-score folds 0-2). Frozen decode:
# raw Stage-2 fold-mean score, global threshold 0.67 (LEGACY_DEV_V1; calibration / expected-F n.s.).
# Usage: bash src/run_test_v3_final.sh <log_dir>
set -u
cd "$(dirname "$0")/.."
L=${1:?log dir}
PY=~/miniconda3/envs/ber310/bin/python
export NUMBA_NUM_THREADS=8
unset HYB_CACHE
run() { name=$1; shift; echo "$(date +%T) START $name"; "$@" > $L/test_v3_$name.log 2>&1; rc=$?; echo "$(date +%T) END $name rc=$rc"; [ $rc -eq 0 ] || { echo "FAILED $name"; exit $rc; }; }
for f in 0 1 2; do
  until grep -q "rc=" $L/test_v3_ce$f.log 2>/dev/null; do sleep 30; done
  grep -q "rc=0" $L/test_v3_ce$f.log || { echo "FAILED ce-score fold $f"; exit 1; }
done
run ce_side $PY -m src.test_hybrid ce-side --arch v3
run stage2 $PY -m src.test_hybrid stage2 --arch v3
run write $PY -m src.test_hybrid write --arch v3 --cal raw --decoder threshold --threshold 0.67
echo "$(date +%T) TEST V3 DONE"
