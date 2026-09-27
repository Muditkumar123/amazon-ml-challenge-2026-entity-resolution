#!/usr/bin/env bash
# DEC-040: HYB-FULL-1 test submission chain (after `test_hybrid retrieve` + `cache` and the test embeddings).
# Usage: bash src/run_test_v2.sh <log_dir>
set -u
cd "$(dirname "$0")/.."
L=${1:?log dir}
PY=~/miniconda3/envs/ber310/bin/python
export NUMBA_NUM_THREADS=8
unset HYB_CACHE
step() { echo "$(date +%T) START $1"; shift; "$@"; rc=$?; echo "$(date +%T) END rc=$rc"; [ $rc -eq 0 ] || { echo "FAILED"; exit $rc; }; }
until grep -q "rc=" $L/test_cache.log 2>/dev/null; do sleep 30; done
grep -q "rc=0" $L/test_cache.log || { echo "test cache FAILED"; exit 1; }
step competition $PY -m src.test_hybrid competition --arch v2 > $L/test_v2_competition.log 2>&1
until grep -q "rc=" $L/test_embed_comb.log && grep -q "rc=" $L/test_embed_name_addr.log; do sleep 30; done
grep -q "rc=0" $L/test_embed_comb.log && grep -q "rc=0" $L/test_embed_name_addr.log || { echo "embeddings FAILED"; exit 1; }
for f in name addr combined; do step neural-$f $PY -m src.test_hybrid neural --field $f --arch v2 > $L/test_v2_neural_$f.log 2>&1; done
step stage1 $PY -m src.test_hybrid stage1 --arch v2 > $L/test_v2_stage1.log 2>&1
step s2feat $PY -m src.test_hybrid s2feat --arch v2 > $L/test_v2_s2feat.log 2>&1
step stage2 $PY -m src.test_hybrid stage2 --arch v2 > $L/test_v2_stage2.log 2>&1
step write $PY -m src.test_hybrid write --arch v2 > $L/test_v2_write.log 2>&1
echo "$(date +%T) TEST V2 DONE"
