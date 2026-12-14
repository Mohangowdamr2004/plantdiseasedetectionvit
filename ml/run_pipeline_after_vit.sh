#!/usr/bin/env bash
# Sequential GPU pipeline that runs AFTER the ViT training job has exited (one heavy job at a time).
#   1. evaluate ViT (this project's checkpoint)         -> ml/reports/eval/vit_b16_v1
#   2. evaluate the legacy third-party ViT (reference)  -> ml/reports/eval/legacy_vit_eval
#   3. train + evaluate MobileNetV2                      -> ml/mobilenet/runs/mnv2_v1, ml/reports/eval/mnv2_v1
#   4. train + evaluate the custom CNN                   -> ml/cnn/runs/cnn_v1,        ml/reports/eval/cnn_v1
#   5. build ml/reports/model_comparison.json from the evaluations above
# A failing step is logged and the next independent step still runs. Output: ml/pipeline_after_vit.log
cd "$(dirname "$0")/.." || exit 1
PY=./.venv-plantify/Scripts/python.exe
LOG=ml/pipeline_after_vit.log
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

step "waiting for ViT training to exit"
# NOTE: the pattern is assembled at run time so the checking powershell process does not match its own command line
# (the first version of this loop matched itself and never exited).
while powershell -NoProfile -Command "\$p='ml\.vit\.'+'train_vit'; if (Get-CimInstance Win32_Process | Where-Object { \$_.ProcessId -ne \$PID -and \$_.Name -match 'python' -and \$_.CommandLine -match \$p }) { exit 0 } else { exit 1 }"; do sleep 45; done
step "ViT training process has exited"

if [ -d ml/vit/runs/vit_b16_v1/best ]; then
  step "EVAL vit_b16_v1"; $PY -m ml.evaluation.evaluate_model --model vit --checkpoint ml/vit/runs/vit_b16_v1/best --name vit_b16_v1 --batch-size 16 --workers 4 >> "$LOG" 2>&1 || step "FAILED: vit eval"
else
  step "SKIP vit eval: no ml/vit/runs/vit_b16_v1/best checkpoint exists"
fi

step "EVAL legacy_vit_eval (reference)"
$PY -m ml.evaluation.evaluate_model --model vit --checkpoint legacy_flask_app/models/trained_model --name legacy_vit_eval --batch-size 16 --workers 4 \
  --provenance "REFERENCE ONLY: legacy_flask_app/models/trained_model, a fine-tune of the third-party Abhiram4/PlantDiseaseDetectorVit2; its training data and any overlap with this test split are unknown" >> "$LOG" 2>&1 || step "FAILED: legacy eval"

step "TRAIN mobilenetv2 (mnv2_v1): 8 epochs, batch 24, fp32"
$PY -m ml.common.train_classifier --arch mobilenetv2 --run-name mnv2_v1 --epochs 8 --batch-size 24 --workers 4 --patience 4 >> "$LOG" 2>&1 || step "FAILED: mobilenetv2 training"
if [ -f ml/mobilenet/runs/mnv2_v1/best.pt ]; then
  step "EVAL mnv2_v1"; $PY -m ml.evaluation.evaluate_model --model mobilenetv2 --checkpoint ml/mobilenet/runs/mnv2_v1/best.pt --name mnv2_v1 --batch-size 32 --workers 4 >> "$LOG" 2>&1 || step "FAILED: mobilenetv2 eval"
fi

step "TRAIN cnn (cnn_v1): 20 epochs, batch 64, fp32"
$PY -m ml.common.train_classifier --arch cnn --run-name cnn_v1 --epochs 20 --batch-size 64 --workers 4 --patience 6 >> "$LOG" 2>&1 || step "FAILED: cnn training"
if [ -f ml/cnn/runs/cnn_v1/best.pt ]; then
  step "EVAL cnn_v1"; $PY -m ml.evaluation.evaluate_model --model cnn --checkpoint ml/cnn/runs/cnn_v1/best.pt --name cnn_v1 --batch-size 64 --workers 4 >> "$LOG" 2>&1 || step "FAILED: cnn eval"
fi

step "COMPARE"
$PY -m ml.evaluation.compare_models --reference legacy_vit=legacy_vit_eval >> "$LOG" 2>&1 || step "FAILED: compare"
step "PIPELINE DONE"
