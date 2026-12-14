"""One-off: appends the three real-world fine-tuned checkpoints to backend/model_registry.json (additive; existing entries are untouched and keep their order)."""
import json
from pathlib import Path

p = Path("backend/model_registry.json")
reg = json.loads(p.read_text(encoding="utf-8"))
new = {
    "vit_rw_v2": {"label": "ViT-B/16 (real-world v2)", "kind": "vit", "role": "real_world", "path": "ml/vit/runs/vit_b16_rw_v2/best", "eval_name": "vit_b16_rw_v2",
                  "description": "The ViT-B/16 above, further fine-tuned on real-world photographs (PlantDoc, PlantWild, PlantSeg, ...) with a laboratory replay buffer. Separate checkpoint; the original is unchanged."},
    "mobilenetv2_rw_v2": {"label": "MobileNetV2 (real-world v2)", "kind": "mobilenetv2", "role": "real_world", "path": "ml/mobilenet/runs/mnv2_rw_v2/best.pt", "eval_name": "mnv2_rw_v2",
                          "description": "The MobileNetV2 above, further fine-tuned on real-world photographs. Separate checkpoint; the original is unchanged."},
    "cnn_rw_v2": {"label": "Custom CNN (real-world v2)", "kind": "cnn", "role": "real_world", "path": "ml/cnn/runs/cnn_rw_v2/best.pt", "eval_name": "cnn_rw_v2",
                  "description": "The custom CNN above, further trained on real-world photographs. Separate checkpoint; the original is unchanged."},
}
models = {}
for k, v in reg["models"].items():
    if k == "vit_legacy":
        models.update(new)
    models[k] = v
for k, v in new.items():
    models.setdefault(k, v)
reg["models"] = models
p.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(list(models))
