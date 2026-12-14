#!/bin/bash
# ViT-B/16 experiments (final run). Same protocol as the MobileNetV2 batch: same init (vit_b16_rw_v3 = the existing baseline), same v3 partition, selection on field val_model,
# then the development roles are evaluated by eval_dev. ONE epoch per run (an epoch is ~15-20 min on the 4 GB GTX 1650 at batch 4 x accum 8); the control run separates "one more epoch"
# from each changed factor. Failure of one run is logged and the next continues.
cd "$(dirname "$0")/../../.."
PY=.venv-plantify/Scripts/python.exe
INIT=ml/vit/runs/vit_b16_rw_v3/best
COMMON="--arch vit --init $INIT --epochs 1 --batch-size 4 --grad-accum 8 --patience 1 --workers 2 --val-workers 1"
LOGD=ml/reports/final_run/logs; mkdir -p $LOGD
echo "=== $(date '+%F %T') START baseline eval vit_rw_v3"
$PY -m ml.realworld.v5.eval_dev --kind vit --checkpoint $INIT --tag baseline_vit_rw_v3 --batch-size 8 > $LOGD/baseline_vit_rw_v3.eval.log 2>&1 || echo "EVAL FAILED baseline"
grep -E "dev_test|val_policy" $LOGD/baseline_vit_rw_v3.eval.log
run() {
  name=$1; shift
  echo "=== $(date '+%F %T') START $name"
  $PY -m ml.realworld.v5.train_exp $COMMON --run-name $name "$@" > $LOGD/$name.train.log 2>&1 || echo "TRAIN FAILED $name (see $LOGD/$name.train.log)"
  if [ -f ml/vit/runs/$name/best/model.safetensors ]; then
    $PY -m ml.realworld.v5.eval_dev --kind vit --checkpoint ml/vit/runs/$name/best --tag $name --batch-size 8 > $LOGD/$name.eval.log 2>&1 || echo "EVAL FAILED $name"
    grep -E "dev_test|val_policy" $LOGD/$name.eval.log
  fi
  echo "=== $(date '+%F %T') END $name"
}
run exp_vit_c0_control --lr 1e-5
run exp_vit_regularized --lr 1e-5 --weight-decay 0.05 --label-smoothing 0.2
echo "ALL VIT EXPERIMENTS FINISHED $(date '+%F %T')"
