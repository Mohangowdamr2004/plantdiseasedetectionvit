#!/bin/bash
# V7 GPU queue 3: crop-view features for the unsupported / unrelated development+test sets (needed to re-fit and check the confirmation threshold of the crop-TTA candidate). Starts after queue 2.
# The two large sets (unsup_dev 4,464 and unsup_test 2,556 photographs) are scored on a fixed random subset of 1,500 each (seed 20261117) to bound the GPU time; V6 and the crop-view rule are compared on the same subset.
cd "$(dirname "$0")/../../.."
PY=.venv-plantify/Scripts/python.exe
LOGD=ml/reports/v7/logs; mkdir -p $LOGD
until grep -q "QUEUE2 FINISHED" ml/reports/v7/logs_queue2.log 2>/dev/null; do sleep 20; done
echo "=== $(date '+%F %T') E3b crop views for the negative sets"
$PY -m ml.realworld.v7.tta_views --sets unrel_dev unrel_test v4_unsupcrop_test unsup_dev unsup_test --subsample 1500 --subsample-sets unsup_dev unsup_test > $LOGD/tta_views_neg.log 2>&1 || echo "TTA NEG FAILED"
echo "=== $(date '+%F %T') QUEUE3 FINISHED"
