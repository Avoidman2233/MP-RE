"""Black-box test for Module C: cross_attention.py

Tests CrossAttentionAggregator — verifies output shapes, attention sum=1, dtype adaptation.
No GPU required.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from mpre.models.cross_attention import CrossAttentionAggregator


def test_cross_attention_shape():
    """Test: output has correct shape."""
    dim = 512
    batch = 6
    n_desc = 20
    n_aspects = 4

    agg = CrossAttentionAggregator(dim=dim, n_aspects=n_aspects, n_heads=4)
    proto_feats = torch.randn(batch, n_desc, dim)

    aspects, attn = agg(proto_feats)

    assert aspects.shape == (batch, n_aspects, dim), \
        f"Expected aspects shape {(batch, n_aspects, dim)}, got {aspects.shape}"
    assert attn.shape == (batch, n_aspects, n_desc), \
        f"Expected attn shape {(batch, n_aspects, n_desc)}, got {attn.shape}"
    print(f"[PASS] test_cross_attention_shape — aspects: {aspects.shape}, attn: {attn.shape}")


def test_attention_sums_to_one():
    """Test: attention weights sum to 1 across descriptions."""
    dim = 256
    batch = 3
    n_desc = 10
    n_aspects = 2

    agg = CrossAttentionAggregator(dim=dim, n_aspects=n_aspects, n_heads=2)
    proto_feats = torch.randn(batch, n_desc, dim)

    _, attn = agg(proto_feats)

    # Sum over description dimension should be ~1.0
    attn_sum = attn.sum(dim=-1)
    assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5), \
        f"Attention sums: {attn_sum}"
    print(f"[PASS] test_attention_sums_to_one — sums: {attn_sum}")


def test_dtype_adaptation():
    """Test: module works correctly with fp32 and fp16 (separate instances)."""
    dim = 256
    batch = 2
    n_desc = 8
    n_aspects = 4

    # fp32 instance
    agg32 = CrossAttentionAggregator(dim=dim, n_aspects=n_aspects)
    proto_fp32 = torch.randn(batch, n_desc, dim)
    aspects_32, _ = agg32(proto_fp32)
    assert aspects_32.dtype == torch.float32

    # fp16 instance (fresh, to avoid _dtype_set flag lock-in)
    agg16 = CrossAttentionAggregator(dim=dim, n_aspects=n_aspects)
    proto_fp16 = torch.randn(batch, n_desc, dim, dtype=torch.float16)
    aspects_16, _ = agg16(proto_fp16)
    assert aspects_16.dtype == torch.float16
    print(f"[PASS] test_dtype_adaptation — fp32 and fp16 both work")


if __name__ == '__main__':
    test_cross_attention_shape()
    test_attention_sums_to_one()
    test_dtype_adaptation()
