"""Module A: CLIP model loading utility.

Extracted verbatim from ATPrompt/trainers/coop_mp_re.py:29-41.
No modifications — pure copy of the working code.

Public API:
    load_clip_to_cpu(cfg) -> clip_model
"""

import torch
from clip import clip


def load_clip_to_cpu(cfg):
    """Load CLIP model to CPU.

    Args:
        cfg: yacs CfgNode with cfg.MODEL.BACKBONE.NAME

    Returns:
        clip_model with attributes:
          .visual          — VisionTransformer
          .transformer     — Transformer
          .token_embedding — Embedding
          .positional_embedding — Parameter
          .ln_final        — LayerNorm
          .text_projection — Parameter
          .logit_scale     — Parameter (scalar)
          .dtype           — torch.dtype
    """
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    design_details = {"trainer": 'CoOp', "vision_depth": 0,
                      "language_depth": 0, "vision_ctx": 0, "language_ctx": 0}
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model
