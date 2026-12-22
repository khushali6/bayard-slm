"""Model configurations.

The final model ("1b") follows the well-studied Llama/TinyLlama recipe:
RMSNorm, rotary position embeddings, SwiGLU MLP, grouped-query attention
(16 query heads share 4 key/value heads -> the KV cache is 4x smaller, which
matters for Part 4), tied input/output embeddings, no biases.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    d_model: int = 2048
    n_layers: int = 22
    n_heads: int = 16
    n_kv_heads: int = 4
    ffn_hidden: int = 5632
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    name: str = "1b"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def n_params(self, include_embedding: bool = True) -> int:
        d, f, hd = self.d_model, self.ffn_hidden, self.head_dim
        attn = d * d + 2 * d * (self.n_kv_heads * hd) + d * d
        mlp = 3 * d * f
        norms = 2 * d
        per_layer = attn + mlp + norms
        emb = self.vocab_size * d
        total = self.n_layers * per_layer + d  # final norm
        if include_embedding:
            total += emb if self.tie_embeddings else 2 * emb
        return total

    def flops_per_token(self, seq_len: int | None = None) -> float:
        """Approximate training FLOPs per token (6N + attention term)."""
        t = seq_len or self.max_seq_len
        n = self.n_params(include_embedding=False)
        attn = 6 * self.n_layers * self.d_model * t  # 2 matmuls, fwd+bwd, causal ~ half
        return 6 * n + attn

    def kv_bytes_per_token(self, bytes_per_el: int = 4) -> int:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * bytes_per_el

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


PRESETS: dict[str, ModelConfig] = {
    # unit tests / CPU engine tests (random weights are fine there)
    "tiny": ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=176, name="tiny"),
    # CPU demos: a few million parameters, trains in minutes
    "s3m": ModelConfig(d_model=256, n_layers=4, n_heads=4, n_kv_heads=2, ffn_hidden=704, name="s3m"),
    # the three small models for the compute sweep (Part 2 step 2)
    "s20m": ModelConfig(d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, ffn_hidden=1024, name="s20m"),
    "s50m": ModelConfig(d_model=512, n_layers=10, n_heads=8, n_kv_heads=2, ffn_hidden=1408, name="s50m"),
    "s120m": ModelConfig(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, ffn_hidden=2048, name="s120m"),
    # the final model: 1.06B parameters (0.99B without the tied embedding), 32k vocabulary
    "1b": ModelConfig(name="1b"),
}


def get_config(name: str, vocab_size: int | None = None) -> ModelConfig:
    cfg = ModelConfig(**asdict(PRESETS[name]))
    if vocab_size is not None:
        cfg.vocab_size = vocab_size
    return cfg
