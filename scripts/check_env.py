"""Environment self-check used by START_PLANTIFY.bat (also runnable by hand:  .venv-1\\Scripts\\python.exe scripts\\check_env.py).

Exit code 0 = every module the application needs imports and the versions are the validated ones; 1 = something is missing or wrong
(the missing names are printed, one per line, prefixed MISSING / MISMATCH, so the launcher can show them and repair the environment).
Imports only; nothing is loaded onto the GPU and no model file is read.
"""
import importlib
import importlib.metadata as md
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# import name -> distribution name (for the version check against requirements.txt)
MODULES = {
    "flask": "Flask", "flask_cors": "flask-cors", "argon2": "argon2-cffi", "numpy": "numpy", "torch": "torch",
    "torchvision": "torchvision", "transformers": "transformers", "safetensors": "safetensors", "huggingface_hub": "huggingface-hub",
    "PIL": "pillow", "sklearn": "scikit-learn", "scipy": "scipy", "pandas": "pandas", "cv2": "opencv-python-headless",
    "qdrant_client": "qdrant-client", "requests": "requests", "yaml": "PyYAML", "pytest": "pytest",
}


def pinned():
    out = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


def main():
    problems = []
    if sys.version_info[:2] != (3, 11):
        problems.append(f"MISMATCH python {sys.version_info.major}.{sys.version_info.minor} (this project is validated on 3.11)")
    pins = pinned()
    for mod, dist in MODULES.items():
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001 - report any import failure, not only ImportError
            problems.append(f"MISSING {mod} ({type(exc).__name__}: {str(exc)[:120]})")
            continue
        want = pins.get(dist.lower().replace("_", "-"))
        if want:
            try:
                have = md.version(dist)
            except md.PackageNotFoundError:
                have = None
            if have != want:
                problems.append(f"MISMATCH {dist} installed={have} required={want}")
    if "--quiet" not in sys.argv:
        try:
            import torch
            print(f"python {sys.version.split()[0]} | torch {torch.__version__} | cuda_available={torch.cuda.is_available()}"
                  + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " (CPU inference)"))
        except Exception:  # noqa: BLE001
            pass
    for p in problems:
        print(p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
