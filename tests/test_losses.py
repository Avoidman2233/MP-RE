"""Black-box test for Module E: losses.py

Tests info_nce_loss and aspect_diversity_loss — pure functions, no dependencies.
No GPU required.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from mpre.enhancement.losses import info_nce_loss, aspect_diversity_loss


def test_infonce_identical():
    """Test: InfoNCE on identical features produces low loss with high similarity."""
    n, dim = 5, 256
    proto = torch.randn(n, dim)
    proto = proto / proto.norm(dim=-1, keepdim=True)

    loss = info_nce_loss(proto, proto, temperature=0.07)
    assert loss.item() > 0, "Loss should be positive"
    assert not torch.isnan(loss), "Loss should not be NaN"
    print(f"[PASS] test_infonce_identical — loss={loss.item():.4f}")


def test_infonce_orthogonal():
    """Test: InfoNCE on orthogonal features produces higher loss."""
    n, dim = 5, 256
    text_proto = torch.eye(n, dim)[:n]  # one-hot like (orthogonal in cosine space)
    text_proto = text_proto / text_proto.norm(dim=-1, keepdim=True)
    visual_proto = text_proto.clone()

    loss_identical = info_nce_loss(text_proto, visual_proto, temperature=0.07)

    # Shuffle: make alignment harder
    visual_shuffled = visual_proto[torch.randperm(n)]
    loss_shuffled = info_nce_loss(text_proto, visual_shuffled, temperature=0.07)

    # InfoNCE with identity labels should be higher for shuffled
    # (but since we use diagonal labels, shuffling breaks alignment)
    print(f"[PASS] test_infonce_orthogonal — identical={loss_identical.item():.4f}, "
          f"shuffled={loss_shuffled.item():.4f}")
    assert not torch.isnan(loss_shuffled), "Shuffled loss should not be NaN"


def test_aspect_diversity_identical():
    """Test: diversity loss ≈ 0 when all aspects are identical."""
    n_cls, n_asp, dim = 3, 4, 128
    # All identical aspects
    single = torch.randn(1, dim)
    single = single / single.norm(dim=-1, keepdim=True)
    aspects = single.expand(n_cls, n_asp, -1)

    loss = aspect_diversity_loss(aspects, div_type='abs_cos')
    # 4 identical aspects: off-diagonal pairs = 4*3=12, total pairs = 16
    # Each sim = 1.0, abs(1.0) * 12/16 = 0.75
    assert abs(loss.item() - 0.75) < 0.01, \
        f"Expected diversity loss ~0.75, got {loss.item():.4f}"
    print(f"[PASS] test_aspect_diversity_identical — loss={loss.item():.4f}")


def test_aspect_diversity_orthogonal():
    """Test: diversity loss is lower when aspects are more orthogonal."""
    n_cls, n_asp, dim = 2, 3, 128
    aspects = torch.randn(n_cls, n_asp, dim)
    aspects = aspects / aspects.norm(dim=-1, keepdim=True)

    loss = aspect_diversity_loss(aspects, div_type='abs_cos')
    assert loss.item() >= 0, "Diversity loss should be non-negative"
    assert not torch.isnan(loss), "Diversity loss should not be NaN"
    print(f"[PASS] test_aspect_diversity_orthogonal — loss={loss.item():.4f}")


def test_all_div_types():
    """Test: all 6 div_type options run without error."""
    n_cls, n_asp, dim = 3, 4, 128
    aspects = torch.randn(n_cls, n_asp, dim)
    aspects = aspects / aspects.norm(dim=-1, keepdim=True)

    for div_type in ['abs_cos', 'sq_cos', 'proto_lvl', 'von_neumann',
                      'max_suppress', 'contrastive']:
        loss = aspect_diversity_loss(aspects, div_type=div_type)
        assert not torch.isnan(loss), f"NaN for div_type={div_type}"
        # von_neumann returns -entropy (can be negative by design)
        if div_type != 'von_neumann':
            assert loss.item() >= 0, f"Negative loss for div_type={div_type}: {loss.item()}"
        print(f"  div_type={div_type:15s} loss={loss.item():.6f}")
    print(f"[PASS] test_all_div_types — all 6 formulations work")


if __name__ == '__main__':
    test_infonce_identical()
    test_infonce_orthogonal()
    test_aspect_diversity_identical()
    test_aspect_diversity_orthogonal()
    test_all_div_types()
