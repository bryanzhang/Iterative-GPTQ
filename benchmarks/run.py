# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Replay the three solvers on the same dense calibration inputs, with restart support."""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import torch
from gptqmodel.quantization import gptq_cuda
from safetensors import safe_open
from safetensors.torch import save_file

from iterative_gptq.backend import config, decoded

from .audit import audit, sha
from .joint import core
from .prepare import ROOT, SPEC
from .solvers import N, fingerprint, solve
from .stream import get_stream, matrix, projection, read, score_hidden, write

ARMS = SPEC["methods"]


def source_id():
    h = hashlib.sha256()
    for folder in (ROOT, ROOT.parent / "iterative_gptq"):
        for file in sorted(folder.glob("*.py")):
            h.update(file.name.encode())
            h.update(file.read_bytes())
    return h.hexdigest()


def capture(stream, block, hidden):
    """Accumulate X'X on the device, without retaining a 262144 x d feature matrix."""
    mod = stream.layer(block).to(stream.device)
    grams, counts, checks, probes = {}, {}, {}, {}

    def collect(p):
        def hook(_, args):
            x = args[0].flatten(0, 1)
            assert x.dtype == torch.float32
            y = x.double()
            if p not in grams:
                grams[p] = y.T @ y
                counts[p] = 0
                probes[p] = torch.linspace(-0.1, 0.1, y.shape[1], device=y.device, dtype=y.dtype)
                checks[p] = y.new_zeros(())
            else:
                grams[p].addmm_(y.T, y)
            checks[p].add_((y @ probes[p]).square().sum())
            counts[p] += len(x)

        return hook

    hooks = [
        mod.get_submodule(projection(p)).register_forward_pre_hook(collect(p))
        for p in dict.fromkeys(matrix.values())
    ]
    pos = torch.arange(hidden.shape[1], device=stream.device)[None]
    out = torch.empty_like(hidden)
    try:
        for j in range(len(hidden)):
            out[j : j + 1].copy_(stream.step(mod, hidden[j : j + 1].to(stream.device), pos))
    finally:
        for h in hooks:
            h.remove()
    assert torch.isfinite(out).all() and set(grams) == set(matrix.values())
    for key, g in grams.items():
        assert counts[key] == N
        g.div_(N)
        diag = g.diagonal()
        assert (diag >= 0).all() and (diag > 0).any() and torch.isfinite(g).all()
        if (diag == 0).any():
            assert (
                torch.count_nonzero(g[diag == 0]) == 0 and torch.count_nonzero(g[:, diag == 0]) == 0
            )
        v = probes[key]
        torch.testing.assert_close(v @ g @ v, checks[key] / N, rtol=1.0e-10, atol=1.0e-12)
    return out, grams


def advance(stream, block, x, packed, records, bits, arm):
    """Replay one separately decoded low-bit block, with FP16 checks at every projection."""

    def hook(mod, args, out):
        assert mod.weight.dtype == args[0].dtype == out.dtype == torch.float16

    mod = stream.layer(block).half()
    for p in stream.projections(block):
        layer = mod.get_submodule(projection(p))
        layer.register_forward_hook(hook)
        y = packed[p][arm]
        assert fingerprint(y) == records[p]["methods"][arm]["packed"]
        layer.weight.copy_(decoded(y, layer.weight.shape, bits))
    out, _ = stream.forward(mod, x)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    return out


def checkpoint(path, state, metadata):
    # Only this new run's rotating, atomic restart file is replaced.
    tmp = path.with_suffix(".tmp")
    save_file(
        {k: x.contiguous() for k, x in state.items()},
        str(tmp),
        metadata={"resume": json.dumps(metadata, allow_nan=False, separators=(",", ":"))},
    )
    tmp.replace(path)


def solve_block(stream, block, states, cfgs, *, solve_fn=solve):
    begin = time.monotonic()
    states["dense"], grams = capture(stream, block, states["dense"])
    torch.cuda.synchronize()
    detail = dict(block=block, calibration_s=time.monotonic() - begin, widths={})
    for b, cfg in cfgs.items():
        records, packed = {}, {}
        for p in stream.projections(block):
            w = stream.tensor(f"model.layers.{block}." + projection(p) + ".weight").float().cuda()
            g = grams[matrix[p]]
            packed[p], methods = solve_fn(w, g, p, cfg)
            records[p] = dict(
                shape=list(w.shape),
                weight_squared=float(w.double().square().sum()),
                methods=methods,
            )
            print(
                "PROJECTION",
                block,
                b,
                p,
                "solver_s",
                *(round(r["seconds"], 3) for r in methods.values()),
                flush=True,
            )
            del w, g
        forward = {}
        for arm in ARMS:
            t = time.monotonic()
            key = f"w{b}_{arm}"
            states[key] = advance(stream, block, states[key], packed, records, b, arm)
            forward[arm] = time.monotonic() - t
        detail["widths"][str(b)] = dict(projections=records, forward_s=forward)
        del packed
    detail["elapsed_s"] = time.monotonic() - begin
    return detail


@torch.inference_mode()
def run_seed(stream, tag, seed):
    directory = Path("outputs")
    settings = ROOT / "protocol.json"
    solve_fn = solve
    torch.manual_seed(seed)
    root = directory / tag
    (root / "cache").mkdir(parents=True, exist_ok=True)
    bits = SPEC["bits"]
    layers = SPEC["models"][tag][1]
    cfgs = {b: config("cuda", b) for b in bits}
    ids, test = stream.tokens("test")
    # Gemma gets BOS as evaluation context only. Keep the original text targets.
    prefix = 1 if tag == "g12" else 0
    cal, token = stream.tokens(f"c4_{seed}")
    env = dict(
        tag=tag,
        seed=seed,
        protocol=sha(settings),
        inputs=sha(ROOT / "inputs" / (tag + ".json")),
        calibration=token,
        test=test,
        source=source_id(),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gptqmodel=importlib.metadata.version("gptqmodel"),
        transformers=importlib.metadata.version("transformers"),
        tf32=torch.backends.cuda.matmul.allow_tf32,
    )
    assert not env["tf32"] and env["gptqmodel"] == SPEC["gptqmodel"]
    progress = root / f"{seed}_progress.json"
    results = root / f"{seed}_results.json"
    if results.exists():
        assert read(results)["environment"] == env
        audit(tag, seed)
        print("ALREADY VERIFIED", tag, seed, flush=True)
        return
    print(time.strftime("%F %T"), "BEGIN", env, flush=True)
    resume = root / "cache" / "resume.safetensors"
    states, blocks = {}, []
    if resume.exists():
        with safe_open(resume, framework="pt") as f:
            data = json.loads(f.metadata()["resume"])
            if data["environment"] == env:
                blocks = data["blocks"]
                states = {k: f.get_tensor(k) for k in f.keys()}
                print("RESUME", tag, seed, len(blocks), flush=True)
            else:
                prev = data["environment"]
                assert prev["tag"] == tag and prev["seed"] != seed
                assert (root / f"{prev['seed']}_results.json").exists(), (
                    "Unfinished seed in restart file"
                )
    if not states:
        states["dense"] = stream.embeddings(cal)
        eval_ids = torch.nn.functional.pad(ids, (prefix, 0), value=2) if prefix else ids
        x = stream.embeddings(eval_ids).half()
        for b in bits:
            for a in ARMS:
                states[f"w{b}_{a}"] = x.clone()
    assert list(states["dense"].shape[:2]) == SPEC["calibration"]
    assert all(entry["block"] == i for i, entry in enumerate(blocks))
    for i in range(len(blocks), layers):
        info = solve_block(stream, i, states, cfgs, solve_fn=solve_fn)
        blocks.append(info)
        log = dict(environment=env, blocks=blocks)
        if i == 0 or (i + 1) % 4 == 0 or i + 1 == layers:
            # At 14B a complete state is 7 GiB. The previous restart file stays valid until rename.
            need = sum(x.numel() * x.element_size() for x in states.values())
            assert shutil.disk_usage(resume.parent).free > need + 2 * 2**30
            checkpoint(resume, states, log)
        write(progress, log)
        print(
            time.strftime("%F %T"),
            "FINISHED BLOCK",
            tag,
            seed,
            i + 1,
            "of",
            layers,
            round(info["calibration_s"], 2),
            round(info["elapsed_s"], 2),
            flush=True,
        )
    assert read(progress)["blocks"] == blocks
    scores = {}
    for b in bits:
        scores[str(b)] = {}
        for a in ARMS:
            key = f"w{b}_{a}"
            hidden = states[key][:, prefix:]
            scores[str(b)][a] = score_hidden(
                stream, hidden, ids, test, torch.float16, key, "test", time.monotonic()
            )
    write(results, dict(environment=env, progress_sha256=sha(progress), scores=scores))
    audit(tag, seed)
    print(time.strftime("%F %T"), "GRID VERIFIED", tag, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=SPEC["models"])
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=SPEC["seeds"], default=SPEC["seeds"]
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this experiment")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available() or not gptq_cuda.block_update_available():
        raise RuntimeError("The full comparison requires the GPTQModel CUDA block update")
    core()
    stream = get_stream(args.tag)
    for seed in args.seeds:
        run_seed(stream, args.tag, seed)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
