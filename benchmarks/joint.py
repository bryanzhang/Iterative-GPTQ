# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Supply the shared GPTQ state to the pinned OneCompression core with native stopping."""

import hashlib
import importlib
import json
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch

from iterative_gptq.backend import decoded, native_layer, pack

from .prepare import ROOT, SPEC


@lru_cache(maxsize=1)
def core():
    """Read only the recorded files at the pinned commit, adding two counters locally."""
    src = Path("data/OneCompression")
    manifest = json.loads((ROOT / "onecompression.json").read_text())
    pin = manifest["commit"]
    assert pin == SPEC["onecompression"]
    dest = Path(".cache") / ("oc_" + pin)
    for name, sha in manifest["files"].items():
        rel = name if name == "LICENSE" else "onecomp/quantizer/jointq/core/" + name
        data = subprocess.check_output(["git", "-C", str(src), "show", pin + ":" + rel])
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"Unexpected OneCompression source for {name}")
        if name == "quantizer.py":
            start = b"        iteration_count = 0\n"
            inc = b"            iteration_count += 1\n"
            assert data.count(start) == data.count(inc) == 1
            data = data.replace(start, start + b"        self.measured_active = []\n")
            data = data.replace(
                inc,
                inc + b"            self.measured_passes = iteration_count\n"
                b"            self.measured_active.append(active_count)\n",
            )
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise RuntimeError(f"Cached source differs at {path}")
    sys.path.insert(0, str(dest.parent.resolve()))
    try:
        module = importlib.import_module(dest.name + ".quantize")
        assert Path(module.__file__).resolve() == (dest / "quantize.py").resolve()
        return module
    finally:
        sys.path.pop(0)


def run_search(w, g, q, s, c, b, n, lam, cap):
    """Call the author core. Diagnostic wrappers observe selection and time without changing it."""
    assert cap is None
    engine = core()
    xx = g * n
    if lam:
        d = xx.diagonal()
        penalty = (d / d.mean()).sqrt()
        d.add_(penalty, alpha=n * lam)
    initial = engine.Solution(
        scales=s.double(),
        assignment=c.to(torch.int8),
        zero_point=torch.zeros_like(s, dtype=torch.int8),
    )
    assert torch.equal(initial.get_dequantized_weight_matrix().float(), q)
    meta = dict(lam=lam)
    clip = engine.Quantizer.initialize_solution_clip_optimize
    choose = engine.select_best_solution
    search = engine.Quantizer.quantize

    def timed_clip(self, *args, **kwargs):
        if w.is_cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        result = clip(self, *args, **kwargs)
        if w.is_cuda:
            torch.cuda.synchronize()
        meta["clip_s"] = time.perf_counter() - t
        return result

    def selected(solutions, names, device, log_level):
        assert names == ["Clip-Optimize", "GPTQ"]
        chosen = choose(solutions, names, device, log_level)
        use_clip = solutions[0].squared_errors <= solutions[1].squared_errors
        meta["clip_rows"] = int(use_clip.sum())
        assert len(use_clip) == len(w)
        return chosen

    def counted(self, solution):
        res = search(self, solution)
        assert "passes" not in meta  # no row batching
        meta["passes"] = self.measured_passes
        if cap is None:
            assert self.epsilon == 1e-12 and self.early_stopping_ratio == 0.1
            improved = torch.stack(self.measured_active).tolist()
            assert len(improved) == self.measured_passes and improved[-1] * 10 < len(w)
            assert all(count * 10 >= len(w) for count in improved[:-1])
            meta["improved"] = improved
        return res

    # The serial solver is the only caller of this private core in this process.
    with (
        patch.object(engine.Quantizer, "initialize_solution_clip_optimize", timed_clip),
        patch.object(engine, "select_best_solution", selected),
        patch.object(engine.Quantizer, "quantize", counted),
    ):
        result = engine.quantize(
            matrix_W=w.cpu().double(),
            matrix_XX=xx,
            dim_n=n,
            bits=b,
            symmetric=True,
            group_size=128,
            device=w.device,
            log_level=0,
            enable_clip_optimize=True,
            enable_clip_optimize_ep=False,
            initial_solutions={"GPTQ": initial},
        )
    scales, codes, z = result.get_quantized_result()
    assert (z == 0).all() and torch.isfinite(scales).all()
    assert (
        1 <= meta["passes"]
        and (cap is None or meta["passes"] <= cap)
        and 0 <= meta["clip_rows"] <= len(w)
    )
    return scales, codes, meta


def refine_joint(w, g, base, p, b, spec):
    layer = native_layer(base, "proj", w.shape, b)
    q = layer.dequantize_weight(dtype=torch.float32).T.contiguous()
    s = layer.scales.T.contiguous().float()
    c = (q.reshape(len(w), -1, 128) / s[:, :, None]).round()
    assert torch.equal(pack(c, b), base["proj.qweight"])
    assert torch.equal((s[:, :, None] * c).flatten(1), q)
    lam = spec["lambda"][str(b)][p]
    n = spec["calibration"][0] * spec["calibration"][1]
    cap = spec["max_passes"]
    scales, codes, first = run_search(w, g, q, s, c, b, n, lam, cap)
    diag = dict(solves=[first], retried=False)
    if lam == 0:
        # The author wrapper measures relative squared error of FP16 reconstructed weights.
        quantized = (scales[:, :, None] * codes).flatten(1).half()
        ratio = float((w - quantized).double().square().sum() / w.double().square().sum())
        assert torch.isfinite(quantized).all()
        diag["relative_error"] = ratio
        del quantized
        if ratio >= spec["retry_ratio"]:
            lam = spec["retry_regularization"]
            scales, codes, retry = run_search(w, g, q, s, c, b, n, lam, cap)
            diag["solves"].append(retry)
            diag["retried"] = True
    out = dict(base)
    out["proj.qweight"] = pack(codes.float(), b)
    out["proj.scales"] = scales.T.contiguous().half()
    expected = (scales.half().float()[:, :, None] * codes).flatten(1)
    assert torch.equal(decoded(out, w.shape, b), expected) and torch.isfinite(expected.half()).all()
    diag.update(
        candidate="GPTQ+Clip-Optimize",
        clip_rows=diag["solves"][-1]["clip_rows"],
        clip_s=sum(a["clip_s"] for a in diag["solves"]),
        passes=diag["solves"][-1]["passes"],
        regularization=lam,
        negative=int((scales.half() < 0).sum()),
        scales=scales.numel(),
    )
    return out, diag
