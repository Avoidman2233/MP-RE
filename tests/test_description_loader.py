"""Black-box test for Module D: description_loader.py

Tests load_gpt_descriptions — verifies output shapes, L2 normalization, mask.
Requires GPU for CLIP encoding (descriptions must be encoded through CLIP text model).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from yacs.config import CfgNode as CN
from mpre.models.description_loader import load_gpt_descriptions, TEMPLATE_FILES
from mpre.models.clip_utils import load_clip_to_cpu


def make_cfg_for_dataset(dataset_name="OxfordPets", n_proto=5):
    """Construct minimal config for description loading."""
    cfg = CN()
    cfg.DATASET = CN()
    cfg.DATASET.NAME = dataset_name
    cfg.MODEL = CN()
    cfg.MODEL.BACKBONE = CN()
    cfg.MODEL.BACKBONE.NAME = "ViT-B/16"
    cfg.TRAINER = CN()
    cfg.TRAINER.MP_RE = CN()
    cfg.TRAINER.MP_RE.N_PROTO = n_proto
    cfg.TRAINER.MP_RE.SINGLE_Q = False
    cfg.INPUT = CN()
    cfg.INPUT.SIZE = [224, 224]
    return cfg


def test_template_files_not_empty():
    """Test: TEMPLATE_FILES has expected entries."""
    assert len(TEMPLATE_FILES) >= 10, f"Expected ≥10 datasets, got {len(TEMPLATE_FILES)}"
    assert "OxfordPets" in TEMPLATE_FILES
    assert "ImageNet" in TEMPLATE_FILES
    print(f"[PASS] test_template_files_not_empty — {len(TEMPLATE_FILES)} datasets")


def test_unknown_dataset_returns_none():
    """Test: unknown dataset returns (None, None)."""
    cfg = make_cfg_for_dataset(dataset_name="UnknownDataset")
    clip_model = load_clip_to_cpu(cfg)
    result = load_gpt_descriptions(cfg, ["class_a", "class_b"], clip_model, 512, torch.float32)
    assert result is None, f"Expected None, got {type(result)}"
    print("[PASS] test_unknown_dataset_returns_none")


def test_load_gpt_descriptions_shape():
    """Test: loaded features have correct shape and L2 normalization. Requires GPU."""
    if not torch.cuda.is_available():
        print("[SKIP] test_load_gpt_descriptions_shape — no GPU available")
        return

    cfg = make_cfg_for_dataset("OxfordPets", n_proto=5)
    clip_model = load_clip_to_cpu(cfg)
    classnames = ["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair"]
    ctx_dim = clip_model.ln_final.weight.shape[0]
    dtype = clip_model.dtype

    padded, mask = load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype)

    assert padded is not None, "Should not return None for OxfordPets"
    assert mask is not None
    assert padded.shape[0] == len(classnames), \
        f"n_classes mismatch: {padded.shape[0]} vs {len(classnames)}"
    assert padded.shape[2] == ctx_dim, \
        f"dim mismatch: {padded.shape[2]} vs {ctx_dim}"
    assert padded.shape[1] <= 5, f"n_proto should be ≤5, got {padded.shape[1]}"
    assert mask.shape == padded.shape[:2], \
        f"mask shape {mask.shape} != padded shape[:2] {padded.shape[:2]}"
    assert mask.dtype == torch.bool, f"mask dtype should be bool, got {mask.dtype}"

    # Check L2 normalization of valid entries
    for c in range(len(classnames)):
        valid = padded[c, mask[c]]
        if len(valid) > 0:
            norms = valid.norm(dim=-1)
            # fp16 precision: norm may be slightly off from 1.0
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-2), \
                f"Class {c}: norms = {norms}"

    print(f"[PASS] test_load_gpt_descriptions_shape — "
          f"padded={padded.shape}, mask={mask.shape}, "
          f"valid per class={(mask.sum(dim=1).int().tolist())}")


if __name__ == '__main__':
    test_template_files_not_empty()
    test_unknown_dataset_returns_none()
    test_load_gpt_descriptions_shape()
