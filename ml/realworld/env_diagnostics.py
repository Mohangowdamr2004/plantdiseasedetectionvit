"""
env_diagnostics.py -- read-only diagnostics of the training environment (PyTorch / CUDA / DataLoader worker start-up / memory).
Writes nothing except stdout.   python -m ml.realworld.env_diagnostics [--workers N]
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader, Dataset


class Dummy(Dataset):
    def __len__(self):
        return 256

    def __getitem__(self, i):
        return torch.zeros(3, 8, 8), i


def ram():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "$o=Get-CimInstance Win32_OperatingSystem;'{0:N2} {1:N2}' -f ($o.FreePhysicalMemory/1MB),($o.TotalVisibleMemorySize/1MB)"],
                         capture_output=True, text=True).stdout.split()
    return float(out[0]), float(out[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    print("interpreter:", sys.executable)
    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    for dll in ("shm.dll", "torch_cpu.dll", "c10.dll", "c10_cuda.dll"):
        try:
            ctypes.WinDLL(os.path.join(lib, dll))
            print(f"  loads in this process: {dll} ok")
        except OSError as e:
            print(f"  FAILED {dll}: {e}")
    free, tot = ram()
    print(f"RAM free {free:.2f} GB of {tot:.2f} GB")
    if torch.cuda.is_available():
        f, t = torch.cuda.mem_get_info()
        print(f"VRAM free {f // 2**20} MiB of {t // 2**20} MiB")
    for w in (0, a.workers):
        t0 = time.time()
        try:
            n = sum(len(y) for _, y in DataLoader(Dummy(), batch_size=16, num_workers=w))
            print(f"DataLoader num_workers={w}: ok ({n} samples, {time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            print(f"DataLoader num_workers={w}: FAILED {type(e).__name__}: {str(e)[:200]}")
    free2, _ = ram()
    print(f"RAM free after test {free2:.2f} GB")


if __name__ == "__main__":
    main()
