# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Shared initialization, validation and synchronized timing for three solvers."""

import time
from hashlib import sha256
from unittest.mock import patch

import torch
from gptqmodel.quantization import gptq_cuda

from iterative_gptq.backend import decoded, start
from iterative_gptq.fit import mse
from iterative_gptq.solver import refine

from .joint import refine_joint
from .prepare import SPEC

N = SPEC["calibration"][0] * SPEC["calibration"][1]


def improve(w, g, base, cfg, *, fused_reencode):
    calls = 0
    kernel = gptq_cuda.gptq_block_update

    def observed(*args, **kwargs):
        nonlocal calls
        calls += 1
        return kernel(*args, **kwargs)

    with patch.object(gptq_cuda, "gptq_block_update", observed):
        result = refine(w, g, base, cfg, nsamples=N, fused_reencode=fused_reencode)
    assert calls == (
        (len(result.tried) - 1) * (w.shape[1] // 128) if w.is_cuda and fused_reencode else 0
    )
    s = result.packed["proj.scales"]
    return result.packed, dict(
        tried=result.tried,
        accepted=result.accepted,
        negative=int((s < 0).sum()),
        scales=s.numel(),
        fused_calls=calls,
    )


def fingerprint(state):
    h = sha256()
    for key, x in sorted(state.items()):
        h.update(f"{key} {x.dtype} {tuple(x.shape)}".encode())
        h.update(memoryview(x.contiguous().cpu().numpy()).cast("B"))
    return h.hexdigest()


def solve(w, g, p, cfg, *, fused_reencode=True, spec=SPEC):
    """Return packed CPU results and audit records. Time only the individual solvers."""
    bits = cfg.bits
    records, packed = {}, {}
    for arm in spec["methods"]:
        if w.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        if arm == "gptq":
            base = start(w, g, cfg, nsamples=N)
            y, diag = base, {}
        elif arm == "iterative":
            y, diag = improve(w, g, base, cfg, fused_reencode=fused_reencode)
        else:
            assert arm == "joint_shared"
            y, diag = refine_joint(w, g, base, p, bits, spec)
        if w.is_cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() if w.is_cuda else 0
        if arm == "gptq":
            initial = fingerprint(base)
        assert fingerprint(base) == initial
        for field in ("proj.g_idx", "proj.qzeros"):
            assert torch.equal(base[field], y[field])
        packed[arm] = {k: v.cpu() for k, v in y.items()}
        raw = decoded(y, w.shape, bits)
        loss = mse(raw, w, g)
        if arm == "gptq":
            original = loss
        if arm == "iterative":
            assert (loss <= original).all()
        assert torch.isfinite(raw.half()).all()
        records[arm] = dict(
            initial=initial,
            packed=fingerprint(packed[arm]),
            seconds=seconds,
            peak_bytes=peak,
            mse=float(loss.mean()),
            werr=float((raw.double() - w.double()).square().sum()),
            diagnostics=diag,
        )
        del raw, y, loss
    return packed, records
