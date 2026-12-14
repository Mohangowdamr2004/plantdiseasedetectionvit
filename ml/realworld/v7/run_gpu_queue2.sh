#!/bin/bash
# V7 GPU queue 2 (the first queue's E5 step stopped at the RAM pre-flight): E5 train + dev evaluation + robustness subset (new and control).
cd "$(dirname "$0")/../../.."
PY=.venv-plantify/Scripts/python.exe
LOGD=ml/reports/v7/logs; mkdir -p $LOGD
echo "=== $(date '+%F %T') E5 train exp_vit_v7_photoaug"
COMMON="--arch vit --init ml/vit/runs/vit_b16_rw_v3/best --epochs 1 --batch-size 4 --grad-accum 8 --patience 1 --workers 2 --val-workers 1 --min-free-ram-gb 0.6"
$PY -m ml.realworld.v7.train_exp_v7 $COMMON --run-name exp_vit_v7_photoaug --lr 1e-5 --aug photo > $LOGD/exp_vit_v7_photoaug.train.log 2>&1 || echo "TRAIN FAILED"
if [ -f ml/vit/runs/exp_vit_v7_photoaug/best/model.safetensors ]; then
  echo "=== $(date '+%F %T') E5 dev evaluation"
  $PY -m ml.realworld.v5.eval_dev --kind vit --checkpoint ml/vit/runs/exp_vit_v7_photoaug/best --tag exp_vit_v7_photoaug --batch-size 8 > $LOGD/exp_vit_v7_photoaug.eval.log 2>&1 || echo "EVAL FAILED"
  CONDS="clean zoom_out_0.6 overexposed_x2 dark_0.3 blur_strong crop_0.7 tilt_0.12 warm_cast rotate_30"
  echo "=== $(date '+%F %T') E5 robustness subset: new"
  $PY -m ml.realworld.v7.robustness --vit-checkpoint ml/vit/runs/exp_vit_v7_photoaug/best --tag exp_vit_v7_photoaug --conditions $CONDS > $LOGD/rob_new.log 2>&1 || echo "ROB NEW FAILED"
  echo "=== $(date '+%F %T') E5 robustness subset: control"
  $PY -m ml.realworld.v7.robustness --vit-checkpoint ml/vit/runs/exp_vit_c0_control/best --tag exp_vit_c0_control --conditions $CONDS > $LOGD/rob_control.log 2>&1 || echo "ROB CONTROL FAILED"
fi
echo "=== $(date '+%F %T') QUEUE2 FINISHED"
