"""Run inside WSL/Linux after installing ROCm PyTorch:  python check_gpu.py
If it prints FAIL for the matmul, retry with:  HSA_OVERRIDE_GFX_VERSION=11.0.0 python check_gpu.py
(RX 7800 XT = gfx1101; the override makes ROCm use the better-supported gfx1100 kernels.)"""
import os
import time

import torch

print("torch", torch.__version__, "| hip", getattr(torch.version, "hip", None))
print("HSA_OVERRIDE_GFX_VERSION =", os.environ.get("HSA_OVERRIDE_GFX_VERSION"))
if not torch.cuda.is_available():
    raise SystemExit("FAIL: no GPU visible to torch (ROCm not set up or GPU not exposed to WSL)")
d = torch.cuda.get_device_properties(0)
print("device:", d.name, "| VRAM GB:", round(d.total_memory / 2**30, 1))
try:
    for dt in (torch.float32, torch.bfloat16):
        a = torch.randn(4096, 4096, device="cuda", dtype=dt)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            b = a @ a
        torch.cuda.synchronize()
        tf = 20 * 2 * 4096**3 / (time.time() - t) / 1e12
        print(f"matmul {dt}: OK, ~{tf:.1f} TFLOPS, finite={bool(torch.isfinite(b).all())}")
    print("PASS: GPU usable for training")
except Exception as e:
    raise SystemExit(f"FAIL: {e}")
