# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Per-row GPTQ refinement with an optional limit on attempts."""

from dataclasses import dataclass

import torch

from .backend import config, decoded, native_layer, pack, signed_proposal, start
from .fit import fit, mse


@dataclass
class Result:
    """The packed GPTQ v2 states, per-row errors and counts for successive attempts."""

    initial: dict[str, torch.Tensor]
    packed: dict[str, torch.Tensor]
    before: torch.Tensor
    after: torch.Tensor
    tried: list[int]
    accepted: list[int]
    bits: int

    def dequantize(self, *, initial=False):
        state = self.initial if initial else self.packed
        shape = (state["proj.scales"].shape[1], state["proj.g_idx"].numel())
        return decoded(state, shape, self.bits)

    @property
    def mean_attempts(self):
        return sum(self.tried) / self.tried[0] if self.tried else 0.0


def refit(W, original, s, G, bits=4, *, signed=False, profile=None):
    r, d = W.shape
    s = s.T.contiguous().float()
    # The packed control was decoded into FP32, and each code times its FP16
    # step is exact in FP32. Check against the bitstream separately below.
    assert (s > 0).all() and torch.isfinite(s).all()
    c = (original.reshape(r, -1, 128) / s[:, :, None]).round()
    assert torch.equal((c * s[:, :, None]).flatten(1), original)
    before = mse(original, W, G)
    steps, boundary = fit(
        c,
        s,
        torch.ones(d, device=W.device),
        G,
        W.double() @ G,
        bits,
        signed=signed,
        profile=profile,
    )
    candidate = (c * steps[:, :, None]).flatten(1)
    proposal = mse(candidate, W, G)
    improved = proposal < before
    final = torch.where(improved[:, None], steps, s)
    after = torch.where(improved, proposal, before)
    return final.T.half().contiguous(), c, before, proposal, after, boundary


@torch.inference_mode()
def refine(w, gram, base, cfg, *, nsamples, fused_reencode, max_rounds=None):
    """Run after initialization. Inputs and the shared base remain unchanged."""
    bits = cfg.bits
    q = decoded(base, w.shape, bits)
    if max_rounds == 0:
        before = mse(q, w, gram)
        return Result(base, dict(base), before, before, [], [], bits)

    steps, c, before, _, current, _ = refit(w, q, base["proj.scales"], gram, bits=bits, signed=True)
    result = dict(base)
    result["proj.scales"] = steps
    assert torch.equal(pack(c, bits), base["proj.qweight"])
    active = torch.where(current < before)[0]
    tried, accepted = [len(w)], [len(active)]
    if max_rounds == 1 or not len(active):
        assert torch.equal(mse(decoded(result, w.shape, bits), w, gram), current)
        return Result(base, result, before, current, tried, accepted, bits)

    layer = native_layer(result, "proj", w.shape, bits)
    s = steps.T.contiguous().float()
    z = layer.unpack_zero_points().T.contiguous().float()
    wg = w.double() @ gram
    H = gram.float()
    memo = {}
    while len(active) and (max_rounds is None or len(tried) < max_rounds):
        tried.append(len(active))
        proposal = signed_proposal(
            w[active],
            H,
            s[active],
            z[active],
            cfg,
            memo,
            nsamples=nsamples,
            fused_reencode=fused_reencode,
        )
        new_s, _ = fit(
            proposal,
            s[active],
            torch.ones(w.shape[1], device=w.device),
            gram,
            wg[active],
            bits,
            signed=True,
        )
        # Evaluate at full shape to keep floating-point reduction order stable.
        candidate = (c * s[:, :, None]).flatten(1)
        candidate[active] = (proposal * new_s[:, :, None]).flatten(1)
        loss = mse(candidate, w, gram)
        keep = loss[active] < current[active]
        active = active[keep]
        accepted.append(len(active))
        c[active], s[active] = proposal[keep], new_s[keep]
        current = torch.minimum(current, loss)
        # Check the actual packed representation after each joint decision.
        result["proj.qweight"] = pack(c, bits)
        result["proj.scales"] = s.T.half().contiguous()
        layer.qweight.copy_(result["proj.qweight"])
        layer.scales.copy_(result["proj.scales"])
        observed = layer.dequantize_weight(dtype=torch.float32).T.contiguous()
        assert torch.equal(observed, (c * s[:, :, None]).flatten(1))
        torch.testing.assert_close(mse(observed, w, gram), current, rtol=1e-12, atol=1e-18)
    observed = mse(decoded(result, w.shape, bits), w, gram)
    assert torch.equal(observed, current) and (observed <= before).all()
    assert accepted[-1] == 0 or len(tried) == max_rounds
    return Result(base, result, before, observed, tried, accepted, bits)


@torch.inference_mode()
def quantize(
    weight: torch.Tensor,
    *,
    bits: int,
    inputs=None,
    gram=None,
    nsamples=None,
    fused=None,
    max_rounds: int | None = None,
) -> Result:
    """Quantize one dense [out, in] projection from inputs or (X.T @ X / N, N).

    max_rounds counts refinement attempts after GPTQ initialization. Zero returns
    GPTQ alone, one fits only scales, and None lets every row stop naturally.
    """
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the solver checks")
    if max_rounds is not None and (
        not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 0
    ):
        raise ValueError("max_rounds must be None or a nonnegative integer")
    if weight.ndim != 2 or min(weight.shape) < 1 or weight.shape[1] % 128 or weight.shape[0] % 32:
        raise ValueError("Expected [out, in] with out divisible by 32 and in divisible by 128")
    if not weight.is_floating_point() or weight.device.type not in ("cpu", "cuda"):
        raise ValueError("Provide floating point weights on CPU or CUDA")
    if (inputs is None) == (gram is None):
        raise ValueError("Supply either inputs or a normalized gram matrix")
    if inputs is not None:
        if (
            nsamples is not None
            or inputs.ndim != 2
            or inputs.shape[1] != weight.shape[1]
            or not len(inputs)
        ):
            raise ValueError("Provide inputs shaped [tokens, in] without nsamples")
        x = inputs.to(device=weight.device, dtype=torch.float64)
        nsamples = len(x)
        gram = (x.T @ x) / nsamples
    else:
        if not isinstance(nsamples, int) or nsamples <= 0 or gram.shape != (weight.shape[1],) * 2:
            raise ValueError("Supply a square normalized gram matrix and positive nsamples")
        gram = gram.to(device=weight.device, dtype=torch.float64)
    if (
        not torch.isfinite(weight).all()
        or not torch.isfinite(gram).all()
        or not torch.allclose(gram, gram.T)
    ):
        raise ValueError("Weights and Gram matrix must be finite and the Gram matrix symmetric")
    if (gram.diagonal() < 0).any() or not (gram.diagonal() > 0).any():
        raise ValueError("Expected a nonzero positive semidefinite Gram matrix")
    if fused is None:
        fused = weight.is_cuda
    if fused and max_rounds not in (0, 1):
        from gptqmodel.quantization import gptq_cuda

        if not weight.is_cuda or not gptq_cuda.block_update_available():
            raise RuntimeError(
                "Native CUDA block update unavailable. Set fused=False for the reference path."
            )
    w = weight.detach().float().contiguous()
    cfg = config(weight.device.type, bits)
    base = start(w, gram, cfg, nsamples=nsamples)
    return refine(
        w, gram, base, cfg, nsamples=nsamples, fused_reencode=fused, max_rounds=max_rounds
    )
