"""A small reproducible CPU example. No checkpoint or dataset required."""

import torch

from iterative_gptq import quantize

torch.set_num_threads(2)
torch.manual_seed(21)
w = torch.randn(64, 256) / 16
x = torch.randn(512, 256)
for bits in (3, 4):
    result = quantize(w, bits=bits, inputs=x)
    print(
        f"W{bits}  MSE {result.before.mean():.7f} -> {result.after.mean():.7f}"
        f"  mean attempts {result.mean_attempts:.2f}  accepted {result.accepted}"
    )
