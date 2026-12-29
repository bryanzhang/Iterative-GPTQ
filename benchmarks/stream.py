# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Stream one dense decoder block at a time and evaluate independent decoded test states."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

from .prepare import ROOT, SOURCES, SPEC, check, digest

matrix = dict(q="q", k="q", v="q", o="o", gate="gate", up="gate", down="down")


def get_stream(tag):
    folder = Path("data") / tag
    manifest = read(ROOT / "inputs" / (tag + ".json"))
    source = SOURCES[tag]
    assert (source["repo"], source["revision"]) == (manifest["model"], manifest["revision"])

    def ids(split):
        x = np.load(folder / "tokens" / (split + ".npy"), allow_pickle=False)
        info = manifest["test"] if split == "test" else manifest["draws"][split.removeprefix("c4_")]
        assert (
            list(x.shape) == SPEC["test" if split == "test" else "calibration"]
            and x.dtype == np.int64
        )
        assert digest(x) == info["sha256"]
        return torch.from_numpy(x), info["sha256"]

    cls = Stream
    if tag == "g12":
        from .gemma import GemmaStream

        cls = GemmaStream
    stream = cls(device="cuda", wait=False, folder=folder, source=source, load_tokens=ids)
    assert stream.config.num_hidden_layers == SPEC["models"][tag][1]
    return stream


def read(path):
    return json.loads(path.read_text())


def write(file, record):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def projection(p):
    return ("self_attn" if p in ("q", "k", "v", "o") else "mlp") + "." + p + "_proj"


class Stream:
    def __init__(self, device, wait, folder, source, load_tokens):
        self.device, self.wait = device, wait
        self.folder = folder
        self.source = source
        self.tokens = load_tokens
        self.verified = set()
        for key in ["config.json", "model.safetensors.index.json"]:
            assert check(folder / key, self.source["files"][key])
        self.index = read(folder / "model.safetensors.index.json")["weight_map"]
        self.config = AutoConfig.from_pretrained(folder, local_files_only=True)
        self.config._attn_implementation = "sdpa"
        if self.source["repo"] in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-14B-Base"):
            from transformers.models.qwen3.modeling_qwen3 import (
                Qwen3DecoderLayer,
                Qwen3RMSNorm,
                Qwen3RotaryEmbedding,
            )

            tied = self.source["repo"] == "Qwen/Qwen3-4B"
            shape = (
                (40, 5120)
                if self.source["repo"] == "Qwen/Qwen3-14B-Base"
                else (36, 2560 if tied else 4096)
            )
            assert (self.config.num_hidden_layers, self.config.hidden_size) == shape
            assert self.config.tie_word_embeddings == tied == ("lm_head.weight" not in self.index)
            self.layer_class, rotary, self.norm_class = (
                Qwen3DecoderLayer,
                Qwen3RotaryEmbedding,
                Qwen3RMSNorm,
            )
        elif self.source["repo"] == "mistralai/Mistral-7B-v0.3":
            from transformers.models.mistral.modeling_mistral import (
                MistralDecoderLayer,
                MistralRMSNorm,
                MistralRotaryEmbedding,
            )

            assert self.config.num_hidden_layers == 32 and self.config.hidden_size == 4096
            assert self.config.sliding_window is None and not self.config.tie_word_embeddings
            self.layer_class, rotary, self.norm_class = (
                MistralDecoderLayer,
                MistralRotaryEmbedding,
                MistralRMSNorm,
            )
        else:
            raise ValueError("Unknown checkpoint")
        self.rope = rotary(config=self.config).to(device)

    def tensor(self, name):
        if name == "lm_head.weight" and self.config.tie_word_embeddings:
            name = "model.embed_tokens.weight"
        file = self.index[name]
        path = self.folder / file
        if file not in self.verified:
            if self.wait and not path.exists():
                print("Waiting for verified model shard", file, flush=True)
                for _ in range(120):
                    if path.exists():
                        break
                    time.sleep(30)
            if not check(path, self.source["files"][file]):
                raise ValueError("missing or invalid model shard " + file)
            self.verified.add(file)
        with safe_open(path, framework="pt") as f:
            return f.get_tensor(name)

    def layer(self, index):
        with torch.device("meta"):
            mod = self.layer_class(self.config, index)
        state = {k: self.tensor(f"model.layers.{index}." + k).float() for k in mod.state_dict()}
        mod.load_state_dict(state, strict=True, assign=True)
        return mod.eval()

    def projections(self, index):
        return tuple(matrix)

    def embeddings(self, ids):
        return self.tensor("model.embed_tokens.weight")[ids].float()

    def step(self, mod, x, pos):
        return mod(
            x,
            attention_mask=None,
            position_ids=pos,
            position_embeddings=self.rope(x, pos),
            use_cache=False,
        )

    def forward(self, mod, hidden, capture=False):
        features = {k: [] for k in dict.fromkeys(matrix.values())} if capture else {}

        def hook(p):
            def store(_, args):
                features[p].append(args[0].flatten(0, 1).cpu())

            return store

        hooks = [
            mod.get_submodule(projection(k)).register_forward_pre_hook(hook(k)) for k in features
        ]
        mod.to(self.device)
        pos = torch.arange(hidden.shape[1], device=self.device)[None]
        result = []
        try:
            for x in hidden.split(1 if capture else 4):
                x = x.to(self.device)
                y = self.step(mod, x, pos)
                result.append(y.cpu())
        finally:
            for handle in hooks:
                handle.remove()
            mod.to("meta")
        out = torch.cat(result)
        assert out.shape == hidden.shape and torch.isfinite(out).all()
        if self.device == "mps":
            torch.mps.empty_cache()
        return out, features


def score_hidden(stream, x, ids, digest, activation_dtype, arm, split, t):
    """Score a completed decoder stream, also used by the layer-interleaved runner."""
    norm = stream.norm_class(stream.config.hidden_size, eps=stream.config.rms_norm_eps)
    norm.weight.copy_(stream.tensor("model.norm.weight"))
    norm.to(device=stream.device, dtype=activation_dtype)
    head = stream.tensor("lm_head.weight").to(activation_dtype).to(stream.device)
    nll = []
    max_cpu_loss_diff = 0.0
    for i, row in enumerate(x):
        out = []
        for left in range(0, len(row) - 1, 256):
            right = min(left + 256, len(row) - 1)
            z = norm(row[left:right].to(stream.device)) @ head.T
            assert z.dtype == activation_dtype
            cap = getattr(stream.config, "final_logit_softcapping", None)
            if cap is not None:
                z = (z / cap).tanh() * cap
            z = z.float()
            y = ids[i, left + 1 : right + 1].to(stream.device)
            loss = z.logsumexp(-1) - z.gather(1, y[:, None]).squeeze(1)
            if not i and not left:
                ref = torch.nn.functional.cross_entropy(
                    z[:32].cpu().double(), y[:32].cpu(), reduction="none"
                )
                max_cpu_loss_diff = float((loss[:32].cpu() - ref).abs().max())
                assert max_cpu_loss_diff < 2e-4
            out.append(loss.cpu())
        nll.append(float(torch.cat(out).double().mean()))
    ppl = math.exp(float(np.mean(nll)))
    assert math.isfinite(ppl)
    print(arm, split, ppl, flush=True)
    return dict(
        nll=nll,
        ppl=ppl,
        token_sha256=digest,
        seconds=time.monotonic() - t,
        dtype=str(activation_dtype).removeprefix("torch."),
        loss_dtype="float32",
        device=stream.device,
        max_cpu_loss_diff=max_cpu_loss_diff,
    )
