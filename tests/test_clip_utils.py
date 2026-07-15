"""Black-box test for Module A: clip_utils.py

Tests load_clip_to_cpu() — loads CLIP model and verifies required attributes.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from yacs.config import CfgNode as CN
from mpre.models.clip_utils import load_clip_to_cpu


def make_minimal_cfg():
    """Construct minimal config for CLIP loading."""
    cfg = CN()
    cfg.MODEL = CN()
    cfg.MODEL.BACKBONE = CN()
    cfg.MODEL.BACKBONE.NAME = "ViT-B/16"
    return cfg


def test_load_clip_to_cpu():
    """Test: load CLIP model and verify attributes."""
    cfg = make_minimal_cfg()
    model = load_clip_to_cpu(cfg)

    # Check all expected attributes exist
    required_attrs = [
        'visual', 'transformer', 'token_embedding',
        'positional_embedding', 'ln_final', 'text_projection',
        'logit_scale', 'dtype'
    ]
    for attr in required_attrs:
        assert hasattr(model, attr), f"Missing attribute: {attr}"

    # Check dtype is a valid floating-point type
    import torch
    assert model.dtype in (torch.float32, torch.float16, torch.bfloat16), \
        f"Unexpected dtype: {model.dtype}"

    # Check logit_scale is a scalar param
    assert isinstance(model.logit_scale, torch.Tensor), \
        "logit_scale should be a Tensor"

    print("[PASS] test_load_clip_to_cpu")


if __name__ == '__main__':
    test_load_clip_to_cpu()
