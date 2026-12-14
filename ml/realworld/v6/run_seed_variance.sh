#!/bin/bash
# V6: seed variance of the control recipes (same recipe as the final-run controls, different --seed). ONE GPU job at a time.
cd "$(dirname "$0")/../../.."
PY=.venv-plantify/Scripts/python.exe
LOGD=ml/reports/v6/logs; mkdir -p $LOGD
run() {  # arch dirname kind name extra...
  arch=$1; dir=$2; kind=$3; name=$4; shift 4
  echo "=== $(date '+%F %T') START $name"
  $PY -m ml.realworld.v5.train_exp --arch $arch --run-name $name "$@" > $LOGD/$name.train.log 2>&1 || echo "TRAIN FAILED $name"
  ck=ml/$dir/runs/$name/best.pt; [ "$arch" = "vit" ] && ck=ml/$dir/runs/$name/best
  if [ -e $ck ]; then
    $PY -m ml.realworld.v5.eval_dev --kind $kind --checkpoint $ck --tag $name --batch-size 8 > $LOGD/$name.eval.log 2>&1 || echo "EVAL FAILED $name"
    grep -E "dev_test|val_policy" $LOGD/$name.eval.log
  fi
  echo "=== $(date '+%F %T') END $name"
}
M="--init ml/mobilenet/runs/mnv2_rw_v3/best.pt --epochs 4 --batch-size 16 --grad-accum 2 --patience 3 --workers 1 --val-workers 0 --min-free-ram-gb 0.5 --lr 1e-4"
run mobilenetv2 mobilenet mobilenetv2 exp_mnv2_c0_control_seed1 $M --seed 1
run mobilenetv2 mobilenet mobilenetv2 exp_mnv2_c0_control_seed2 $M --seed 2
run vit vit vit exp_vit_c0_control_seed1 --init ml/vit/runs/vit_b16_rw_v3/best --epochs 1 --batch-size 4 --grad-accum 8 --patience 1 --workers 1 --val-workers 0 --min-free-ram-gb 0.5 --lr 1e-5 --seed 1
echo "ALL SEED RUNS FINISHED $(date '+%F %T')"
