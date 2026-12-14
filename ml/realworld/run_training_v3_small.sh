#!/bin/bash
# MobileNetV2 then custom CNN, v3 data (same recipe as v2, partitions_v3). Stops at the first failure.
cd "$(dirname "$0")/../.."
PY=.venv-plantify/Scripts/python.exe
$PY -m ml.realworld.train_v3 --arch mobilenetv2 --run-name mnv2_rw_v3 --init ml/mobilenet/runs/mnv2_rw_v2/best.pt --epochs 15 --batch-size 16 --grad-accum 2 --lr 2e-4 --patience 4 --workers 2 > ml/realworld/train_mnv2_v3.log 2>&1 || { echo "mnv2 failed"; exit 1; }
$PY -m ml.realworld.train_v3 --arch cnn --run-name cnn_rw_v3 --init ml/cnn/runs/cnn_rw_v2/best.pt --epochs 25 --batch-size 64 --lr 5e-4 --patience 6 --workers 2 > ml/realworld/train_cnn_v3.log 2>&1
echo done
