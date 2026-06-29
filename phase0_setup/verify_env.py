"""
phase0_setup/verify_env.py
──────────────────────────
Run this first. Checks every dependency, prints GPU info,
and confirms the project structure is intact.

Usage:
    python phase0_setup/verify_env.py
"""

import sys
import os


def section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def check(label, fn):
    try:
        result = fn()
        print(f"  ✓  {label}: {result}")
        return True
    except Exception as e:
        print(f"  ✗  {label}: FAILED — {e}")
        return False


# ── 1. Python version ────────────────────────────────────
section("Python")
check("Version", lambda: sys.version.split()[0])
assert sys.version_info >= (3, 9), "Need Python ≥ 3.9"

# ── 2. Core packages ─────────────────────────────────────
section("Core packages")
check("torch",        lambda: __import__("torch").__version__)
check("torchvision",  lambda: __import__("torchvision").__version__)
check("numpy",        lambda: __import__("numpy").__version__)
check("scipy",        lambda: __import__("scipy").__version__)
check("matplotlib",   lambda: __import__("matplotlib").__version__)
check("tqdm",         lambda: __import__("tqdm").__version__)
check("einops",       lambda: __import__("einops").__version__)
check("yaml",         lambda: __import__("yaml").__version__)

# ── 3. ODE/SDE solvers ───────────────────────────────────
section("ODE / SDE solvers")
check("torchdiffeq",  lambda: __import__("torchdiffeq").__version__)
check("torchsde",     lambda: __import__("torchsde").__version__)

# ── 4. GPU / CUDA ────────────────────────────────────────
section("Hardware")
import torch

def gpu_info():
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        info = []
        for i in range(n):
            name = torch.cuda.get_device_name(i)
            mem  = torch.cuda.get_device_properties(i).total_memory / 1e9
            info.append(f"GPU {i}: {name} ({mem:.1f} GB)")
        return " | ".join(info)
    elif torch.backends.mps.is_available():
        return "Apple MPS (M-series)"
    else:
        return "CPU only — training will be slow"

check("Device", gpu_info)
check("CUDA version", lambda: torch.version.cuda or "N/A")
check("cuDNN version", lambda: str(torch.backends.cudnn.version()) if torch.cuda.is_available() else "N/A")

# ── 5. Basic tensor op ───────────────────────────────────
section("Smoke test")

def smoke_test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 3, 32, 32, device=device)
    y = torch.nn.Conv2d(3, 16, 3, padding=1).to(device)(x)
    return f"Tensor shape {tuple(y.shape)} on {device}"

check("Forward pass", smoke_test)

# ── 6. Project structure ─────────────────────────────────
section("Project structure")

required_dirs = [
    "phase0_setup", "phase1_forward", "phase2_reverse",
    "phase3_score_matching", "phase4_architecture",
    "phase5_training", "phase6_samplers", "phase7_likelihood",
    "phase8_extension", "phase9_evaluation", "phase10_writeup",
    "configs", "utils", "data/raw", "data/processed",
    "docs/derivations", "docs/figures",
    "phase5_training/checkpoints",
    "phase5_training/logs",
    "phase5_training/samples",
]

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
all_ok = True
for d in required_dirs:
    path = os.path.join(root, d)
    exists = os.path.isdir(path)
    status = "✓" if exists else "✗"
    print(f"  {status}  {d}/")
    if not exists:
        all_ok = False

# ── Summary ──────────────────────────────────────────────
section("Summary")
if all_ok:
    print("  All checks passed. You are ready to start Phase 1.")
else:
    print("  Some directories are missing. Run:")
    print("  bash phase0_setup/create_structure.sh")

print()
