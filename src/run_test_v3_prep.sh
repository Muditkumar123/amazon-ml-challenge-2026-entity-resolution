#!/usr/bin/env bash
# DEC-040: HYB-FULL-V3 test inputs prepared ahead of the V3 models (ret-v3 test cache, sides,
# Stage-1 V3, collective features, CE hard set). CE scoring / Stage-2 / write run later.
# Usage: bash src/run_test_v3_prep.sh <log_dir>
set -u
cd "$(dirname "$0")/.."
L=${1:?log dir}
PY=~/miniconda3/envs/ber310/bin/python
PYG=~/miniconda3/envs/ber310-shootout/bin/python
export NUMBA_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
unset HYB_CACHE
run() { name=$1; shift; echo "$(date +%T) START $name"; "$@" > $L/test_v3_$name.log 2>&1; rc=$?; echo "$(date +%T) END $name rc=$rc"; [ $rc -eq 0 ] || { echo "FAILED $name"; exit $rc; }; }
until grep -q "rc=" $L/test_embed_comb.log && grep -q "rc=" $L/test_embed_name_addr.log; do sleep 30; done
grep -q "rc=0" $L/test_embed_comb.log && grep -q "rc=0" $L/test_embed_name_addr.log || { echo "embeddings FAILED"; exit 1; }
run nsearch $PYG -m src.test_hybrid nsearch --device cuda:1
run cache $PY -m src.test_hybrid cache --arch v3
run competition $PY -m src.test_hybrid competition --arch v3
for f in name addr combined; do run neural_$f $PY -m src.test_hybrid neural --field $f --arch v3; done
for f in 0 1 2; do [ -f models/HYB-FULL-V3/stage1_lgb_fold$f.txt ] || { echo "missing Stage-1 fold $f"; exit 1; }; done
run stage1 $PY -m src.test_hybrid stage1 --arch v3
run s2feat $PY -m src.test_hybrid s2feat --arch v3
run ce_hardset $PY -m src.test_hybrid ce-hardset --arch v3
echo "$(date +%T) TEST V3 PREP DONE"
