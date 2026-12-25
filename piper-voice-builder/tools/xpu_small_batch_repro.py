#!/usr/bin/env python3
"""Intel XPU: Piper period-discriminator conv backward at small batches. On torch 2.10.0+xpu (oneDNN 3.10.2), B70,
2026-12-18: fp32 fails at batch 4-8 ("could not create a primitive"), works from 10; bf16 works at all sizes.
Re-run after a torch upgrade; if fp32 batch 8 passes, train_auto.MIN_BATCH["xpu"] can go."""
import torch
torch.manual_seed(0)
dev = torch.device("xpu")
conv = torch.nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0)).to(dev)
for dtype in ("fp32", "bf16"):
    for mb in (4, 6, 8, 10, 12, 16, 24, 32):
        x = torch.randn(mb, 32, 249, 11, device=dev, requires_grad=True)
        try:
            with torch.autocast("xpu", dtype=torch.bfloat16, enabled=dtype == "bf16"):
                y = conv(x)
            y.float().square().mean().backward()
            torch.xpu.synchronize()
            r = "ok"
        except RuntimeError as e:
            r = "FAIL " + str(e)[:40]
        print(dtype, "mb", mb, r, flush=True)
