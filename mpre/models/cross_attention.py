"""Module C: Cross-Attention Aggregator for multi-aspect prototype decomposition.

Extracted verbatim from ATPrompt/trainers/coop_mp_re.py:63-99.
No modifications — pure copy of the working code.

Public API:
    CrossAttentionAggregator(dim, n_aspects).forward(proto_feats) -> (aspects, attn_weights)
"""

import torch
import torch.nn as nn


class CrossAttentionAggregator(nn.Module):
    """Multi-head cross-attention: aspect queries attend to prototype features.

    Args:
        dim: feature dimension
        n_aspects: number of aspect queries (default 4)
        n_heads: number of attention heads (default 4)

    Forward:
        proto_feats: (batch, n_descriptions, dim)
        Returns:
            aspects: (batch, n_aspects, dim)
            attn_weights: (batch, n_aspects, n_descriptions) — mean over heads
    """

    def __init__(self, dim, n_aspects=4, n_heads=4):
        super().__init__()
        self.n_aspects = n_aspects
        self.aspect_queries = nn.Parameter(torch.randn(n_aspects, dim) * 0.02)
        head_dim = dim // n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self._dtype_set = False

    def _ensure_dtype(self, proto_feats):
        if not self._dtype_set:
            dt = proto_feats.dtype
            self.aspect_queries.data = self.aspect_queries.data.to(dt)
            self.q_proj = self.q_proj.to(dt)
            self.k_proj = self.k_proj.to(dt)
            self.v_proj = self.v_proj.to(dt)
            self.out_proj = self.out_proj.to(dt)
            self._dtype_set = True

    def forward(self, proto_feats):
        self._ensure_dtype(proto_feats)
        B, N, D = proto_feats.shape
        q = self.aspect_queries.unsqueeze(0).expand(B, -1, -1)
        q = self.q_proj(q).view(B, self.n_aspects, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(proto_feats).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(proto_feats).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, self.n_aspects, D)
        out = self.out_proj(out)
        return out, attn.mean(dim=1)
