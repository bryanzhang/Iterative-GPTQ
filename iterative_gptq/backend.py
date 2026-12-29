# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Adapter for the native per-projection GPTQModel solver and GPTQ v2 layout."""

from importlib.metadata import version

import torch
from gptqmodel import QuantizeConfig
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, gptq
from gptqmodel.quantization.quantizer import WeightGrid

GS = 128
fields = ("qweight", "qzeros", "g_idx", "scales")


def config(device, bits):
    if bits not in (3, 4):
        raise ValueError("Supported bit widths are 3 and 4")
    if version("gptqmodel") != "7.15.0":
        raise RuntimeError("This adapter requires gptqmodel==7.15.0")
    cfg = QuantizeConfig(
        bits=bits, group_size=GS, device=device, offload_to_disk=False, compile=False
    )
    if not (
        cfg.damp_percent == 0.05
        and cfg.act_group_aware
        and cfg.sym
        and not cfg.desc_act
        and not cfg.static_groups
    ):
        raise RuntimeError("Unexpected GPTQModel defaults")
    return cfg


class FixedGrid(gptq.GPTQ):
    """Keep the upstream GPTQ block pass and AGA order, replace only grid fitting."""

    def prepare_block_grid(self, weight, hessian=None, correction=None, *, fit_whole_row=True):
        # AGA sorts the diagonal *after* GPTQModel neutralizes silent channels.
        # Read that same diagonal so each fixed step follows its original group.
        assert hessian is not None and not fit_whole_row
        dead = super().prepare_block_grid(weight, hessian, correction, fit_whole_row=False)
        diag = hessian.diagonal().clone()
        assert torch.isfinite(diag).all() and (diag > 0).all()
        _, values = gptq.compute_local_perms(diag, GS, return_values=True)
        self.order = gptq.compute_global_perm(diag, GS, precomputed_values=values).tolist()
        return dead

    def _fit_weight_params(self, weight, quantizer=None, limits=None):
        assert quantizer is None and weight.size(1) == GS
        k = self.order[self.counter]
        q = self.quantizer
        q._prepared_grid_cache = None
        q.scale = self.steps[:, k : k + 1].contiguous()
        q.zero = self.zeros[:, k : k + 1].contiguous()
        q.code_lo = torch.zeros_like(q.scale)
        q.code_hi = torch.full_like(q.scale, 2**self.qcfg.bits - 1)
        self.counter += 1
        q._last_grid = WeightGrid(q.scale, q.zero, q.code_lo, q.code_hi)
        return q._last_grid

    def hessian_inverse(self, H):
        if "inverse" not in self.memo:
            self.memo["inverse"] = super().hessian_inverse(H)
        return self.memo["inverse"]


def propose(target, H, steps, zeros, cfg, memo, *, nsamples=16384, fused_reencode=False):
    m, n = target.shape
    layer = torch.nn.Linear(n, m, bias=False, device="meta")
    layer.weight = torch.nn.Parameter(target, requires_grad=False)
    solver = FixedGrid(layer, qcfg=cfg)
    if fused_reencode:
        # Set maxq for GPTQModel's native CUDA dispatch. FixedGrid still supplies
        # each row's existing steps and zero points, including mirrored grids.
        solver.quantizer.configure(perchannel=True)
    solver.H = H.clone()
    solver.nsamples = nsamples
    solver.memo, solver.counter = memo, 0
    solver.steps, solver.zeros = steps, zeros
    Q, s, z, _, _, _, damp, _ = solver.quantize()
    assert solver.counter == n // GS and torch.equal(steps, s) and torch.equal(zeros, z)
    assert damp == 0.05
    codes = (Q.reshape(m, -1, GS) / steps[:, :, None]).round()
    unsigned = codes + zeros[:, :, None]
    assert unsigned.min() >= 0 and unsigned.max() < 2**cfg.bits
    assert torch.equal(Q, (codes * steps[:, :, None]).flatten(1))
    return codes


def signed_proposal(W, H, s, z, cfg, memo, *, nsamples=16384, fused_reencode=False):
    """Use the native positive-step kernel without losing the W3 endpoint -4."""
    # For s < 0, s*(u-z) = |s|*((maxq-u)-(maxq-z)).
    # Only the temporary grid changes. Restore the original packed zero point.
    flip = s < 0
    mirrored = torch.where(flip, (2**cfg.bits - 1) - z, z)
    c = propose(
        W, H, s.abs(), mirrored, cfg, memo, nsamples=nsamples, fused_reencode=fused_reencode
    )
    return torch.where(flip[:, :, None], -c, c)


def pack(c, bits=4):
    if bits == 3:
        from gptqmodel.nn_modules.qlinear import _pack_rows_3

        assert c.min() >= -4 and c.max() <= 3
        return _pack_rows_3((c.flatten(1).T.int() + 4).contiguous())
    assert bits == 4
    # GPTQModel TorchLinear W4 v2, eight unsigned nibbles per int32 word.
    r = c.shape[0]
    raw = (c.int() + 8).reshape(r, -1, 8)
    return (
        (raw << (4 * torch.arange(8, dtype=torch.int32, device=c.device)))
        .sum(2, dtype=torch.int32)
        .T.contiguous()
    )


def native_layer(packed, name, shape, bits=4):
    r, d = shape
    assert bits in (3, 4)
    layer = TorchLinear(
        bits=bits,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=d,
        out_features=r,
        format=FORMAT.GPTQ_V2,
        compile=False,
    )
    device = packed[name + ".qweight"].device
    if device.type != "cpu":
        layer.to(device)
    for k in fields:
        value = packed[name + "." + k]
        target = getattr(layer, k)
        assert target.shape == value.shape and target.dtype == value.dtype
        target.copy_(value)
    layer.post_init()
    assert torch.equal(layer.g_idx, torch.arange(d, device=device) // 128)
    assert (layer.unpack_zero_points() == 2 ** (bits - 1)).all()
    return layer


def start(w, gram, cfg, *, nsamples):
    m, n = w.shape
    model = torch.nn.Linear(n, m, bias=False, device="meta")
    model.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    task = gptq.GPTQ(model, qcfg=cfg)
    task.quantizer.configure(perchannel=True)
    task.H = gram.float().mul_(2.0)
    task.nsamples = nsamples
    q, s, z, gid, _, _, damp, ns = task.quantize()
    zero = 1 << (cfg.bits - 1)
    assert (
        ns == nsamples
        and damp == 0.05
        and (z == zero).all()
        and torch.equal(gid, torch.arange(n, device=w.device) // 128)
    )
    codes = (q.reshape(m, -1, 128) / s[:, :, None]).round()
    assert torch.equal(q, (codes * s[:, :, None]).flatten(1))
    assert codes.min() >= -zero and codes.max() < zero and (s.half() > 0).all()
    assert s.half().isfinite().all()
    if cfg.bits == 3:
        from gptqmodel.nn_modules.qlinear import _pack_rows_3

        values = torch.full((m, n // 128), zero, dtype=torch.int32, device=w.device)
        zeros = _pack_rows_3(values).T.contiguous()
    else:
        zeros = torch.full((n // 128, m // 8), -2004318072, dtype=torch.int32, device=w.device)
    return {
        "proj.qweight": pack(codes, cfg.bits),
        "proj.qzeros": zeros,
        "proj.g_idx": gid.int(),
        "proj.scales": s.T.contiguous().half(),
    }


def decoded(packed, shape, bits=4):
    layer = native_layer(packed, "proj", shape, bits)
    return layer.dequantize_weight(dtype=torch.float32).T.contiguous()
