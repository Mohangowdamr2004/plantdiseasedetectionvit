#!/bin/bash
# MobileNetV2 single-factor experiments (final run, 2026-11-16). ONE GPU job at a time; a failure of one run is logged and the next run continues.
# Protocol: every run starts from the SAME checkpoint (mnv2_rw_v3 = the existing baseline), trains 4 more epochs on the SAME v3 partition (field/controlled/replay; the evaluation roles
# are never read by training), selects its best epoch on field val_model macro-F1, and is then evaluated on the development roles by eval_dev.
# exp_mnv2_c0 is the CONTROL (unchanged recipe, same extra epochs) so that "more training" is separated from each changed factor.
cd "$(dirname "$0")/../../.."
PY=.venv-plantify/Scripts/python.exe
INIT=ml/mobilenet/runs/mnv2_rw_v3/best.pt
COMMON="--arch mobilenetv2 --init $INIT --epochs 4 --batch-size 16 --grad-accum 2 --patience 3 --workers 2 --val-workers 1"
LOGD=ml/reports/final_run/logs; mkdir -p $LOGD
run() {   # name, extra args...
  name=$1; shift
  echo "=== $(date '+%F %T') START $name"
  $PY -m ml.realworld.v5.train_exp $COMMON --run-name $name "$@" > $LOGD/$name.train.log 2>&1 || echo "TRAIN FAILED $name (see $LOGD/$name.train.log)"
  if [ -f ml/mobilenet/runs/$name/best.pt ]; then
    $PY -m ml.realworld.v5.eval_dev --kind mobilenetv2 --checkpoint ml/mobilenet/runs/$name/best.pt --tag $name > $LOGD/$name.eval.log 2>&1 || echo "EVAL FAILED $name"
    grep -E "dev_test|val_policy" $LOGD/$name.eval.log
  fi
  echo "=== $(date '+%F %T') END $name"
}
run exp_mnv2_c0_control --lr 1e-4
run exp_mnv2_aug_strong --lr 1e-4 --aug strong
run exp_mnv2_sampler_balanced --lr 1e-4 --sampler balanced
run exp_mnv2_lr_onecycle --lr 4e-4 --schedule onecycle
run exp_mnv2_regularized --lr 1e-4 --weight-decay 0.05 --label-smoothing 0.2 --dropout 0.3
run exp_mnv2_ft_gentle_backbone --lr 3e-5 --head-lr 3e-4
echo "ALL MNV2 EXPERIMENTS FINISHED $(date '+%F %T')"
