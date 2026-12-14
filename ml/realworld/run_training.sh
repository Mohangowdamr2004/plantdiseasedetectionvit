#!/bin/bash
# Fine-tunes the three models on real-world photographs, ONE AT A TIME, in the order MobileNetV2 -> custom CNN -> ViT-B/16.
# Stops at the first failure (never skips silently). Started by hand, only after the environment diagnostics (docs/REALWORLD_TRAINING_ENV.md).
cd "$(dirname "$0")/../.."
PY=.venv-plantify/Scripts/python.exe
run() {  # name, log, args...
  name=$1; log=$2; shift 2
  echo "$(date +%T) START $name" >> ml/realworld/run_training.log
  $PY -m ml.realworld.train_rw "$@" > "$log" 2>&1
  rc=$?
  st=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['status'])" "$(grep -o 'ml/[a-z]*/runs/[A-Za-z0-9_]*' <<< "$*" | head -1)/training_summary.json" 2>/dev/null)
  echo "$(date +%T) END $name exit=$rc status=$st" >> ml/realworld/run_training.log
  if [ $rc -ne 0 ]; then echo "$(date +%T) STOPPING: $name failed" >> ml/realworld/run_training.log; exit 1; fi
}
run mnv2 ml/realworld/train_mnv2.log --arch mobilenetv2 --run-name mnv2_rw_v2 --init ml/mobilenet/runs/mnv2_v1/best.pt --epochs 15 --batch-size 16 --grad-accum 2 --lr 2e-4 --patience 4
run cnn ml/realworld/train_cnn.log --arch cnn --run-name cnn_rw_v2 --init ml/cnn/runs/cnn_v1/best.pt --epochs 25 --batch-size 64 --lr 5e-4 --patience 6
run vit ml/realworld/train_vit.log --arch vit --run-name vit_b16_rw_v2 --init ml/vit/runs/vit_b16_v1/best --epochs 6 --batch-size 4 --grad-accum 8 --lr 2e-5 --patience 2
echo "$(date +%T) ALL DONE" >> ml/realworld/run_training.log
