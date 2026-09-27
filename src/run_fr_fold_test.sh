#!/usr/bin/env bash
# DEC-044: V3.2-FR test submission (after fr_fold test-rescore folds 0-2).
set -u
cd "$(dirname "$0")/.."
L=${1:?log dir}
PY=~/miniconda3/envs/ber310/bin/python
unset HYB_CACHE
for f in 0 1 2; do until grep -q "rc=" $L/fr_test_f$f.log 2>/dev/null; do sleep 15; done; grep -q "rc=0" $L/fr_test_f$f.log || { echo "FAILED rescore $f"; exit 1; }; done
$PY -m src.fr_fold test-side > $L/fr_test_side.log 2>&1 || { echo "FAILED test-side"; exit 1; }
$PY -m src.test_hybrid write --arch v3 --threshold 0.67 --gate --ownership drop --score-side stage2_test_fold \
    --out-dir output/HYB-FULL-V3.2-FR > $L/fr_write.log 2>&1 || { echo "FAILED write"; exit 1; }
echo "$(date +%T) FR TEST DONE"
