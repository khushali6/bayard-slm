"""Decoder-only transformer, written from scratch in plain PyTorch.

Two forward paths share the same weights:

* ``forward``        - training: whole sequences, fused SDPA attention.
* ``forward_cached`` - inference: one chat, new tokens attend to a past KV
                       cache supplied by the engine (paged blocks gathered
                       into one tensor). Attention here is written out by hand
                       so that it is deterministic and easy to reason about.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def rope_cache(head_dim: int, n_pos: int, theta: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / head_dim))
    t = torch.arange(n_pos, device=device, dtype=torch.float64)
    freqs = torch.outer(t, inv)  # [n_pos, hd/2]
    return freqs.cos().float(), freqs.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., T, hd]; cos/sin: [T, hd/2]. Rotates pairs (x[2i], x[2i+1])."""
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.hd, cfg.d_model, bias=False)

    def qkv(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q, k, v = self.qkv(x, cos, sin)
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))

    def forward_cached(self, x, cos, sin, past_k, past_v):
        """x: [1, T, d]; past_k/v: [Hkv, Lp, hd]. Returns (out, k_new, v_new)."""
        _, t, _ = x.shape
        q, k, v = self.qkv(x, cos, sin)
        q, k, v = q[0], k[0], v[0]  # [H, T, hd], [Hkv, T, hd]
        kk = torch.cat([past_k, k], dim=1) if past_k is not None else k
        vv = torch.cat([past_v, v], dim=1) if past_v is not None else v
        lp = kk.shape[1] - t
        g = self.n_heads // self.n_kv
        qg = q.view(self.n_kv, g, t, self.hd).float()
        scores = torch.matmul(qg, kk.float().unsqueeze(1).transpose(-1, -2)) / math.sqrt(self.hd)
        # causal mask: new token i (absolute lp+i) may see keys j <= lp+i
        if t > 1:
            i = torch.arange(t, device=x.device).unsqueeze(1)
            j = torch.arange(lp + t, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(j > (lp + i), float("-inf"))
        p = torch.softmax(scores, dim=-1)
        y = torch.matmul(p, vv.float().unsqueeze(1)).to(x.dtype)  # [Hkv, g, T, hd]
        y = y.reshape(self.n_heads, t, self.hd).transpose(0, 1).reshape(1, t, -1)
        return self.wo(y), k, v


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))

    def forward_cached(self, x, cos, sin, pk, pv):
        a, k, v = self.attn.forward_cached(self.attn_norm(x), cos, sin, pk, pv)
        x = x + a
        return x + self.mlp(self.mlp_norm(x)), k, v


class SLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self._rope_tab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # float32 always, per device
        self.grad_checkpoint = False
        self.reset_parameters()

    def reset_parameters(self):
        std = 0.02
        out_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.ones_(p)
            elif name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, out_std)
            else:
                nn.init.normal_(p, 0.0, std)

    def _rope(self, start: int, t: int, device):
        key = str(device)
        tab = self._rope_tab.get(key)
        if tab is None or tab[0].shape[0] < start + t:
            n = max(start + t, self.cfg.max_seq_len * 2)
            tab = rope_cache(self.cfg.head_dim, n, self.cfg.rope_theta, device)
            self._rope_tab[key] = tab
        return tab[0][start:start + t], tab[1][start:start + t]

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: [B, T]. targets: [B, T] with -100 for positions not trained on."""
        _, t = idx.shape
        cos, sin = self._rope(0, t, idx.device)
        x = self.tok_emb(idx)
        for layer in self.layers:
            if self.grad_checkpoint and self.training:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def forward_cached(self, tokens: torch.Tensor, start_pos: int,
                       past_k: torch.Tensor | None, past_v: torch.Tensor | None):
        """One chat. tokens: [T] new token ids at absolute positions start_pos..start_pos+T-1.
        past_k/past_v: [n_layers, Hkv, start_pos, hd] or None.
        Returns logits [T, V] and new k, v: [n_layers, Hkv, T, hd]."""
        t = tokens.shape[0]
        cos, sin = self._rope(start_pos, t, tokens.device)
        x = self.tok_emb(tokens.unsqueeze(0))
        ks, vs = [], []
        for li, layer in enumerate(self.layers):
            pk = past_k[li] if past_k is not None and past_k.shape[2] > 0 else None
            pv = past_v[li] if past_v is not None and past_v.shape[2] > 0 else None
            x, k, v = layer.forward_cached(x, cos, sin, pk, pv)
            ks.append(k)
            vs.append(v)
        logits = self.lm_head(self.norm(x))[0]
        return logits, torch.stack(ks), torch.stack(vs)


def model_fingerprint(model: SLM) -> str:
    """Stable ID of a set of weights: sha256 over config + a sample of every tensor.

    Every ROM block carries this, so a block written by a different model
    (or a different checkpoint of the same model) is never reused."""
    import hashlib

    h = hashlib.sha256(model.cfg.to_json().encode())
    for name, p in sorted(model.state_dict().items()):
        flat = p.detach().reshape(-1)
        step = max(1, flat.numel() // 4096)
        sample = flat[::step][:4096].float().cpu().contiguous()
        h.update(name.encode())
        h.update(sample.numpy().tobytes())
    return h.hexdigest()[:16]
