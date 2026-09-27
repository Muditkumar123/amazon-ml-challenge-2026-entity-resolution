#!/usr/bin/env bash
# DEC-043: HYB-FULL-V4 GPU schedule (MiniLM folds 0/1 already launched on cuda:0 / cuda:1).
set -u
cd "$(dirname "$0")/.."
L=${1:?log dir}
PYG=~/miniconda3/envs/ber310-shootout/bin/python
export TOKENIZERS_PARALLELISM=false
waitrc() { until grep -q "rc=" $L/$1 2>/dev/null; do sleep 20; done; grep -q "rc=0" $L/$1 || { echo "FAILED $1"; exit 1; }; }
run() { log=$1; shift; "$@" > $L/$log 2>&1; echo "rc=$?" >> $L/$log; }
( waitrc v4_minilm_f0.log; run v4_minilm_f2.log $PYG -m src.v4_dualce minilm-train --fold 2 --device cuda:0
  waitrc v4_minilm_f2.log; run v4_minilm_test2.log $PYG -m src.v4_dualce minilm-test --fold 2 --device cuda:0 ) &
( waitrc v4_minilm_f1.log; run v4_minilm_test1.log $PYG -m src.v4_dualce minilm-test --fold 1 --device cuda:1
  waitrc v4_minilm_f0.log; run v4_minilm_test0.log $PYG -m src.v4_dualce minilm-test --fold 0 --device cuda:1
  for s in US India; do for f in 0 1 2; do run v4_minilm_loco_${s}_$f.log $PYG -m src.v4_dualce minilm-loco --source $s --fold $f --device cuda:1; done; done ) &
wait
echo "$(date +%T) V4 GPU DONE"
