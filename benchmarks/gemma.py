# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 text-only decoder with the checkpoint's shared K/V projections."""

import math

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4_unified import modeling_gemma4_unified as hf

from .stream import Stream, check, matrix, projection


class GemmaStream(Stream):
    layer_class = hf.Gemma4UnifiedTextDecoderLayer
    norm_class = hf.Gemma4UnifiedRMSNorm

    def __init__(self, device, wait, folder, source, load_tokens):
        self.device, self.wait, self.folder = device, wait, folder
        self.source, self.tokens = source, load_tokens
        file = "model.safetensors"
        for key in ("config.json", file):
            if not check(folder / key, source["files"][key]):
                raise ValueError("Invalid Gemma file " + key)
        self.verified = {file}
        with safe_open(folder / file, framework="pt") as f:
            self.index = {k: file for k in f.keys()}
            assert all(f.get_slice(k).get_dtype() == "BF16" for k in self.index)
            self.numel = sum(math.prod(f.get_slice(k).get_shape()) for k in self.index)
        assert self.numel == 11959730224
        cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
        assert cfg.model_type == "gemma4_unified"
        self.configure(cfg.get_text_config())
        assert self.tied == tuple(range(5, 48, 6)) and self.config.num_hidden_layers == 48
        assert self.config.sliding_window == 1024 and self.config.final_logit_softcapping == 30
        for split in ("test", "c4_21"):
            ids, _ = self.tokens(split)
            assert 0 <= ids.min() and ids.max() < self.config.vocab_size
            for control in (cfg.image_token_id, cfg.audio_token_id, cfg.video_token_id):
                assert not (ids == control).any()
        # Validate every text parameter and layer buffer, including scalar residual factors.
        expected = {"embed_tokens.weight", "norm.weight"}
        with torch.device("meta"):
            for i in range(self.config.num_hidden_layers):
                layer = self.layer_class(self.config, i)
                assert layer.self_attn.is_causal
                assert (layer.self_attn.v_proj is None) == (i in self.tied)
                for p in self.projections(i):
                    assert layer.get_submodule(projection(p)).in_features % 128 == 0
                expected.update(f"layers.{i}.{key}" for key in layer.state_dict())
        prefix = "model.language_model."
        assert expected == {k[len(prefix) :] for k in self.index if k.startswith(prefix)}
        print(
            "VERIFIED Gemma text tensors",
            len(expected),
            "projections",
            sum(len(self.projections(i)) for i in range(48)),
            flush=True,
        )

    def configure(self, cfg):
        self.config = cfg
        cfg._attn_implementation = "sdpa"
        assert cfg.attention_k_eq_v and cfg.tie_word_embeddings and not cfg.num_kv_shared_layers
        self.tied = tuple(i for i, t in enumerate(cfg.layer_types) if t == "full_attention")
        self.rope = hf.Gemma4UnifiedTextRotaryEmbedding(config=cfg).to(self.device)

    def tensor(self, name):
        if name == "lm_head.weight":
            name = "model.embed_tokens.weight"
        assert name.startswith("model.")
        return super().tensor("model.language_model." + name[6:])

    def projections(self, index):
        return tuple(p for p in matrix if p != "v" or index not in self.tied)

    def embeddings(self, ids, dtype=torch.float32):
        x = self.tensor("model.embed_tokens.weight")[ids].to(dtype)
        return x * torch.tensor(self.config.hidden_size**0.5, dtype=dtype)

    def step(self, mod, x, pos):
        typ = self.config.layer_types[mod.layer_idx]
        mask_fn = (
            hf.create_causal_mask
            if typ == "full_attention"
            else hf.create_sliding_window_causal_mask
        )
        # The unified model supplies all -1 block IDs even for text-only inputs.
        # An implicit causal SDPA mask can round differently on CUDA.
        block_ids = (
            torch.full(x.shape[:2], -1, dtype=torch.long, device=x.device)
            if self.config.use_bidirectional_attention == "vision"
            else None
        )
        mask = mask_fn(
            config=self.config,
            inputs_embeds=x,
            attention_mask=None,
            cache=None,
            position_ids=pos,
            block_sequence_ids=block_ids,
        )
        return mod(
            x,
            shared_kv_states={},
            attention_mask=mask,
            position_ids=pos,
            position_embeddings=self.rope(x, pos, typ),
            cache=None,
        )
