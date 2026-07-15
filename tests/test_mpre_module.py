"""Black-box test for Module F: MPREModule

Tests all 4 public API methods — requires GPU for GPT description encoding.
Tests that don't need descriptions use random tensors only.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from yacs.config import CfgNode as CN
from mpre.enhancement.module import MPREModule
from mpre.models.clip_utils import load_clip_to_cpu


def make_cfg(dataset="OxfordPets", n_proto=3, n_aspects=4,
             use_visual=True, use_aspect=True):
    """Construct minimal config for MPREModule."""
    cfg = CN()
    cfg.DATASET = CN()
    cfg.DATASET.NAME = dataset
    cfg.MODEL = CN()
    cfg.MODEL.BACKBONE = CN()
    cfg.MODEL.BACKBONE.NAME = "ViT-B/16"
    cfg.TRAINER = CN()
    cfg.TRAINER.MP_RE = CN()
    cfg.TRAINER.MP_RE.USE_PROTOTYPE = True
    cfg.TRAINER.MP_RE.USE_VISUAL = use_visual
    cfg.TRAINER.MP_RE.USE_ASPECT = use_aspect
    cfg.TRAINER.MP_RE.N_PROTO = n_proto
    cfg.TRAINER.MP_RE.N_ASPECTS = n_aspects
    cfg.TRAINER.MP_RE.SINGLE_Q = False
    cfg.INPUT = CN()
    cfg.INPUT.SIZE = [224, 224]
    return cfg


def test_mpre_instantiation():
    """Test: MPREModule can be instantiated and has expected attributes. Requires GPU."""
    if not torch.cuda.is_available():
        print("[SKIP] test_mpre_instantiation — no GPU")
        return

    cfg = make_cfg()
    clip_model = load_clip_to_cpu(cfg)
    classnames = ["Abyssinian", "Bengal", "Birman"]

    mpre = MPREModule(cfg, classnames, clip_model)

    assert hasattr(mpre, 'proto_gate'), "Missing proto_gate"
    assert hasattr(mpre, 'visual_proj'), "Missing visual_proj"
    assert hasattr(mpre, 'alpha_tv'), "Missing alpha_tv"
    # Global class-agnostic gate: single scalar shared across all classes.
    # Shape (1,) — broadcasts to (n_cls, dim) during forward.
    assert mpre.proto_gate.shape == (1,), \
        f"proto_gate should be global scalar (1,), got: {mpre.proto_gate.shape}"
    # Initial gate value ≈ 0.5 (sigmoid(0))
    assert 0.49 < torch.sigmoid(mpre.proto_gate).item() < 0.51, \
        f"Initial gate not ~0.5: {torch.sigmoid(mpre.proto_gate).item()}"

    print(f"[PASS] test_mpre_instantiation — n_cls={mpre.n_cls}, "
          f"n_aspects={mpre.n_aspects}, dim={mpre.dim}")


def test_enhance_text_features():
    """Test: enhance_text_features produces L2-normalized output of same shape."""
    if not torch.cuda.is_available():
        print("[SKIP] test_enhance_text_features — no GPU")
        return

    cfg = make_cfg()
    clip_model = load_clip_to_cpu(cfg)
    classnames = ["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair"]

    mpre = MPREModule(cfg, classnames, clip_model)
    mpre = mpre.cuda()

    # Random text features
    text_features = torch.randn(len(classnames), mpre.dim, device='cuda')
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    enhanced = mpre.enhance_text_features(text_features)

    assert enhanced.shape == text_features.shape, \
        f"Shape changed: {enhanced.shape} vs {text_features.shape}"
    norms = enhanced.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
        f"Enhanced not L2-normalized: norms={norms}"
    # Should differ from input (unless gate=0 and proto=0)
    diff = (enhanced - text_features).abs().max().item()
    print(f"[PASS] test_enhance_text_features — max delta={diff:.4f}")


def test_compute_visual_prototype():
    """Test: compute_visual_prototype produces correct shape."""
    if not torch.cuda.is_available():
        print("[SKIP] test_compute_visual_prototype — no GPU")
        return

    cfg = make_cfg()
    clip_model = load_clip_to_cpu(cfg)
    classnames = ["Abyssinian", "Bengal", "Birman"]

    mpre = MPREModule(cfg, classnames, clip_model)
    mpre = mpre.cuda()

    batch = 16
    image_features = torch.randn(batch, mpre.dim, device='cuda')
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    labels = torch.randint(0, 3, (batch,), device='cuda')

    visual_protos = mpre.compute_visual_prototype(image_features, labels)

    assert visual_protos.shape == (3, mpre.dim), \
        f"Expected (3, {mpre.dim}), got {visual_protos.shape}"
    norms = visual_protos.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
        f"Visual protos not L2-normalized: {norms}"
    print(f"[PASS] test_compute_visual_prototype — shape={visual_protos.shape}")


def test_compute_extra_losses():
    """Test: compute_extra_losses returns valid dict."""
    if not torch.cuda.is_available():
        print("[SKIP] test_compute_extra_losses — no GPU")
        return

    cfg = make_cfg()
    clip_model = load_clip_to_cpu(cfg)
    classnames = ["Abyssinian", "Bengal", "Birman", "Bombay"]

    mpre = MPREModule(cfg, classnames, clip_model)
    mpre = mpre.cuda()

    batch = 16
    image_features = torch.randn(batch, mpre.dim, device='cuda')
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    labels = torch.randint(0, 4, (batch,), device='cuda')

    losses = mpre.compute_extra_losses(image_features, labels)

    assert isinstance(losses, dict), f"Expected dict, got {type(losses)}"
    for k, v in losses.items():
        assert not torch.isnan(v), f"NaN in loss '{k}'"
        assert v.item() >= 0 or k == 'aspect_div', \
            f"Negative loss '{k}': {v.item()}"
        print(f"  {k}: {v.item():.4f}")
    print(f"[PASS] test_compute_extra_losses — {len(losses)} loss terms")


def test_no_gpt_template_graceful():
    """Test: dataset without GPT template — module still instantiable."""
    if not torch.cuda.is_available():
        print("[SKIP] test_no_gpt_template_graceful — no GPU")
        return

    cfg = make_cfg(dataset="NoSuchDataset")
    clip_model = load_clip_to_cpu(cfg)
    classnames = ["class_a", "class_b"]

    mpre = MPREModule(cfg, classnames, clip_model)
    # Should not crash — desc_features just won't be registered
    assert mpre.n_cls == 2
    print("[PASS] test_no_gpt_template_graceful")


if __name__ == '__main__':
    test_mpre_instantiation()
    test_enhance_text_features()
    test_compute_visual_prototype()
    test_compute_extra_losses()
    test_no_gpt_template_graceful()
