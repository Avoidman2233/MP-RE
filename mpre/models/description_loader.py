"""Module D: GPT description loader for MP-RE prototypes.

Merged from ATPrompt/trainers/coop_mp_re.py:25-41 and trainers/proto_utils.py.
Uses Module A (clip_utils) for CLIP model loading.
Supports SINGLE_Q ablation mode for single-query templates.

Public API:
    TEMPLATE_FILES: dict[str, str]  — dataset name → template JSON filename
    load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype) -> (padded, mask) | (None, None)
"""

import os
import json
import torch

from clip import clip
from mpre.models.clip_utils import load_clip_to_cpu

TEMPLATE_FILES = {
    "OxfordPets": "pets_prompts_full.json", "OxfordFlowers": "flower_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json", "StanfordCars": "cars_prompts_full.json",
    "Food101": "food_prompts_full.json", "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json", "EuroSAT": "eurosat_prompts_full.json",
    "UCF101": "ucf_prompts_full.json", "Caltech101": "cal_prompts_full.json",
    "ImageNet": "imagenet_prompts_full.json",
}


def load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype):
    """Load GPT-generated class descriptions and encode them via CLIP text encoder.

    Args:
        cfg: yacs CfgNode with cfg.DATASET.NAME and cfg.TRAINER.MP_RE.{N_PROTO, SINGLE_Q}
        classnames: list[str] — class names
        clip_model: CLIP model (used only for dtype/dim; a temp copy is loaded for encoding)
        ctx_dim: int — CLIP text feature dimension
        dtype: torch.dtype — target dtype

    Returns:
        (padded_features, mask) where:
            padded_features: (n_classes, max_descriptions, ctx_dim) — L2 normalized
            mask: (n_classes, max_descriptions) — True for valid entries
        OR (None, None) if dataset has no GPT template.
    """
    mp = cfg.TRAINER.MP_RE
    ds = cfg.DATASET.NAME
    tf = TEMPLATE_FILES.get(ds)
    if tf is None:
        return None

    # Support single-Q ablation
    if getattr(mp, 'SINGLE_Q', False):
        tf = tf.replace("_full", "_singleQ")

    # Support custom template directory (e.g., output/templates_deepseek)
    template_dir = getattr(mp, 'TEMPLATE_DIR', 'templates')

    with open(os.path.join(template_dir, tf), "r") as f:
        gpt_dict = json.load(f)

    classnames_fmt = [name.replace("_", " ") for name in classnames]
    tmp_clip = load_clip_to_cpu(cfg).cuda()

    all_desc_features = []
    max_len = 0
    for name in classnames_fmt:
        descs = gpt_dict.get(name, [name])
        descs = descs[:mp.N_PROTO]
        tokens = clip.tokenize(descs).cuda()
        with torch.no_grad():
            feats = tmp_clip.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        all_desc_features.append(feats)
        max_len = max(max_len, feats.shape[0])

    del tmp_clip
    torch.cuda.empty_cache()

    padded = torch.zeros(len(classnames), max_len, ctx_dim, dtype=dtype)
    mask = torch.zeros(len(classnames), max_len, dtype=torch.bool)
    for i, feats in enumerate(all_desc_features):
        n = feats.shape[0]
        padded[i, :n] = feats
        mask[i, :n] = True

    return padded, mask
