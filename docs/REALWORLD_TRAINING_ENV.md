# Real-world fine-tuning: training-environment recovery (2026-11-15)

Everything below was observed on this machine during the session; nothing is inferred from documentation.

## 1. What failed first

The first attempt chained three fine-tuning runs (`ml/realworld/run_training.sh`, old version). Result: MobileNetV2 stopped with `torch.OutOfMemoryError`; the custom CNN trained one epoch and then its DataLoader workers died with `OSError: [WinError 1114] ... Error loading ...\torch\lib\shm.dll`; the ViT step was queued behind it. No improved checkpoint was produced.

## 2. Environment (verified)

| Item | Value |
|---|---|
| Interpreter | `.venv-plantify` (Python 3.11.4; venv launcher -> `...\Python311\python.exe`) |
| PyTorch / torchvision | 2.6.0+cu118 / 0.21.0+cu118; CUDA 11.8, cuDNN 9.1.0, `torch.cuda.is_available()` = True |
| GPU | GeForce GTX 1650, compute capability 7.5, 4096 MiB (about 3.3 GiB free at boot after Windows), driver 462.30 |
| RAM | 7.87 GB total, typically 0.8 - 2.0 GB free during the session (browsers, editors, other apps) |
| Page file | `C:\pagefile.sys`, 24 GB allocated |
| Minimal tests | import torch, CPU tensor op, CUDA matmul: all OK; `ctypes.WinDLL` loads `shm.dll`, `torch_cpu.dll`, `c10.dll`, `c10_cuda.dll`: all OK; DataLoader with 0 and 4 workers: OK (`python -m ml.realworld.env_diagnostics`) |

## 3. Processes (checked before anything was stopped)

* Plantify (confirmed by command line and parent chain): `bash ml/realworld/run_training.sh` (PIDs 23152 and 15504), `train_rw --arch cnn ...` (26072, launcher; 31308, interpreter) and nine `multiprocessing.spawn` DataLoader workers (children of 31308). Only this tree was stopped, with `taskkill /T` on the root; after that GPU memory fell from 3,125 MiB to 134 MiB.
* **Not touched:** `ChatGPT.exe` (OpenAI Codex app, PID 8012), which is registered as a GPU compute client, and every other process on the machine.

## 4. Diagnosed causes

**GPU out-of-memory (MobileNetV2).** Not a model-size problem: MobileNetV2 at batch 16 peaks at 1,281 MiB and at batch 32 about 2.2 GiB (earlier measurement). The failing run (batch 32) reported 2.30 GiB allocated by PyTorch while only 2.6 MiB of the 4 GiB was free. The previous chain launched training the moment the last feature file of the baseline extraction appeared, **while the extraction process still held its CUDA context (about 1.9 GiB measured earlier, `nvidia-smi` 1,917 MiB)**. Two Plantify jobs therefore shared a 4 GiB card; the second one lost. This is a scheduling race of the project's own scripts, not an environment defect.

**`shm.dll` / WinError 1114.** The DLL is intact and loads in a fresh process; workers start normally when memory is available. WinError 1114 ("a DLL initialisation routine failed") is what Windows returns when a new process cannot initialise because system resources are exhausted. At the time of failure: about 1.0 GB of RAM free, and the trainer had 4 persistent training workers plus 2 x 4 persistent validation workers, each one a fresh process that re-imports torch (about 0.3 GB each). **Cause: too many DataLoader worker processes for 7.9 GB of RAM** (one epoch trained fine in the main process; the failure appeared when the validation loaders spawned their workers). I did not prove the exhaustion with a controlled reproduction: the conclusion rests on the successful loads/worker tests above, the worker count at the time and the free-RAM figures. **No DLL was replaced and PyTorch was not reinstalled; the diagnostics gave no reason to.**

## 5. Fixes (all in `ml/realworld/train_rw.py`, `run_training.sh`)

1. **Preflight** before anything is written: refuse to start if free VRAM is below the measured need (ViT 2,900 / MobileNetV2 1,800 / CNN 1,200 MiB) or free RAM below 1.2 GB; the message lists the processes on the GPU.
2. **Workers:** 3 persistent training workers; validation uses 1 non-persistent worker (exists only during a validation pass); `prefetch_factor` 2.
3. **Memory-safe batch configuration, fp32 (AMP stays off: slower on this GPU, see PROJECT_STATUS section 1):** MobileNetV2 batch 16 x gradient accumulation 2 (effective 32), CNN batch 64, ViT batch 4 x accumulation 8 (effective 32).
4. **Monitoring:** every log line carries peak VRAM and free RAM; peak VRAM and the summary go to `training_summary.json`.
5. **Clean shutdown / honest failure:** `try / except / finally` records `status` (`completed`, `failed`, `interrupted`) and the reason, writes the checkpoint SHA-256, loss curves, and releases the loaders and CUDA cache; a failure re-raises.
6. **Orchestration:** `run_training.sh` is started by hand, runs MobileNetV2 -> CNN -> ViT strictly one at a time and stops at the first non-zero exit.
7. The two failed run directories were renamed (`_failed_attempt1_*`), not deleted; versioned checkpoints are never overwritten (`train_rw` refuses an existing run name).

## 6. Smoke tests before the full runs (all passed)

| Model | Config | Peak VRAM | Result |
|---|---|---|---|
| MobileNetV2 | batch 16 x 2, 640 samples | 1,281 MiB | forward/backward, validation, checkpoint, SHA-256 |
| Custom CNN | batch 64, 3 workers (the configuration that failed) | 1,271 MiB | same |
| ViT-B/16 | batch 4 x 8, 160 samples | 1,797 MiB | same |
