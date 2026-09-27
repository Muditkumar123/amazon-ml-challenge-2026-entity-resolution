#!/usr/bin/env bash
# HYB-FULL-V3 orchestration (DEC-039/040). Waits for the 3 Stage-1 folds, then runs the rest.
# Usage: bash src/run_hyb_full_v3.sh <log_dir>
set -u
cd "$(dirname "$0")/.."
L=${1:?log dir}
PY=~/miniconda3/envs/ber310/bin/python
PYG=~/miniconda3/envs/ber310-shootout/bin/python
export HYB_CACHE=v3 NUMBA_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
G="base retrieval competition neural"
step() { echo "$(date +%T) START $1"; shift; "$@"; rc=$?; echo "$(date +%T) END rc=$rc"; [ $rc -eq 0 ] || { echo "FAILED"; exit $rc; }; }
until [ "$(cat $L/v3_s1_f0.log $L/v3_s1_f1.log $L/v3_s1_f2.log 2>/dev/null | grep -c 'rc=0')" -ge 3 ]; do
  if cat $L/v3_s1_f*.log 2>/dev/null | grep -q 'rc=[1-9]'; then echo "stage1 fold FAILED"; exit 1; fi
  sleep 60
done
step stage1-predict $PY -m src.stack_v3 stage1-predict --groups $G > $L/v3_s1_predict.log 2>&1
step stage2-features $PY -m src.stack_v3 stage2-features > $L/v3_s2feat.log 2>&1
step ce-hardset $PYG -m src.stack_v3 ce-hardset > $L/v3_ce_hardset.log 2>&1
step ce-loco-hardset $PY -m src.stack_v3 ce-loco-hardset > $L/v3_ce_loco_hardset.log 2>&1
( $PYG -m src.stack_v3 ce-train --fold 0 --device cuda:0 > $L/v3_ce_f0.log 2>&1; echo "rc=$?" >> $L/v3_ce_f0.log;
  $PYG -m src.stack_v3 ce-train --fold 2 --device cuda:0 > $L/v3_ce_f2.log 2>&1; echo "rc=$?" >> $L/v3_ce_f2.log ) &
( $PYG -m src.stack_v3 ce-train --fold 1 --device cuda:1 > $L/v3_ce_f1.log 2>&1; echo "rc=$?" >> $L/v3_ce_f1.log;
  for f in 0 1 2; do $PYG -m src.stack_v3 ce-loco-train --source US --fold $f --device cuda:1 > $L/v3_celoco_US_$f.log 2>&1; echo "rc=$?" >> $L/v3_celoco_US_$f.log; done ) &
wait
for f in 0 1 2; do grep -q "rc=0" $L/v3_ce_f$f.log || { echo "CE fold $f FAILED"; exit 1; }; done
( for f in 0 1; do $PYG -m src.stack_v3 ce-loco-train --source India --fold $f --device cuda:0 > $L/v3_celoco_India_$f.log 2>&1; echo "rc=$?" >> $L/v3_celoco_India_$f.log; done ) &
( $PYG -m src.stack_v3 ce-loco-train --source India --fold 2 --device cuda:1 > $L/v3_celoco_India_2.log 2>&1; echo "rc=$?" >> $L/v3_celoco_India_2.log ) &
step ce-side $PY -m src.stack_v3 ce-side > $L/v3_ce_side.log 2>&1
step stage2-train $PY -m src.stack_v3 stage2-train --groups $G --threads 48 > $L/v3_s2train.log 2>&1
step calibrate $PY -m src.stack_v3 calibrate > $L/v3_calibrate.log 2>&1
step evaluate $PY -m src.stack_v3 evaluate > $L/v3_evaluate.log 2>&1
wait
for s in US India; do step ce-loco-side-$s $PY -m src.stack_v3 ce-loco-side --source $s > $L/v3_celoco_side_$s.log 2>&1; done
( $PY -m src.hybrid loco --exp v3_classical --features $G --source US > $L/v3_loco_c_US.log 2>&1; echo "rc=$?" >> $L/v3_loco_c_US.log;
  $PY -m src.hybrid loco --exp v3_ce --features $G ce --source US > $L/v3_loco_ce_US.log 2>&1; echo "rc=$?" >> $L/v3_loco_ce_US.log ) &
( $PY -m src.hybrid loco --exp v3_classical --features $G --source India > $L/v3_loco_c_India.log 2>&1; echo "rc=$?" >> $L/v3_loco_c_India.log;
  $PY -m src.hybrid loco --exp v3_ce --features $G ce --source India > $L/v3_loco_ce_India.log 2>&1; echo "rc=$?" >> $L/v3_loco_ce_India.log ) &
wait
echo "$(date +%T) HYB-FULL-V3 PIPELINE DONE"
