"""Qwen3 in MLX, small enough to read in one sitting.

The diffusion checkpoint (dllm-hub A2D-Qwen3) is plain Qwen3 with the causal mask
removed, so one class serves both models: pass causal=False for diffusion and
causal=True (with a cache) for the autoregressive baseline.
"""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        d = c["hidden_size"]
        self.q_proj = nn.Linear(d, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(d, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, d, bias=False)
        self.q_norm = nn.RMSNorm(self.hd, eps=c["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(self.hd, eps=c["rms_norm_eps"])
        self.rope = nn.RoPE(self.hd, traditional=False, base=c["rope_theta"])

    def __call__(self, x, mask, cache):
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, L, self.nh, -1)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, self.nkv, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.nkv, -1).transpose(0, 2, 1, 3)
        off = cache[0].shape[2] if cache else 0
        q, k = self.rope(q, offset=off), self.rope(k, offset=off)
        if cache is not None:
            if cache:
                k = mx.concatenate([cache[0], k], axis=2)
                v = mx.concatenate([cache[1], v], axis=2)
            cache[:] = [k, v]
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd**-0.5, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c["hidden_size"], c["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])

    def __call__(self, x, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = [Block(c) for _ in range(c["num_hidden_layers"])]
        self.norm = nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])

    def __call__(self, ids, causal=False, cache=None, last=None):
        """Logits for the final `last` positions (all positions when last is None)."""
        x = self.embed_tokens(ids)
        mask = "causal" if causal and ids.shape[1] > 1 else None
        for i, layer in enumerate(self.layers):
            x = layer(x, mask, cache[i] if cache is not None else None)
        if last is not None:
            x = x[:, -last:]
        return self.embed_tokens.as_linear(self.norm(x))


def load(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    assert cfg["tie_word_embeddings"], "expected tied embeddings"
    model = Qwen3(cfg)
    w = mx.load(str(path / "model.safetensors"))
    w = {k.removeprefix("model."): v for k, v in w.items() if k != "lm_head.weight"}
    model.load_weights(list(w.items()), strict=True)
    mx.eval(model.parameters())
    return model
