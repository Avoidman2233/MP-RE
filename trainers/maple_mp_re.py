import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import json
from collections import defaultdict

from dassl.engine import TRAINER_REGISTRY
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from .maple_atp import (
    load_clip_to_cpu, TextEncoder, MultiModalPromptLearner,
    CustomCLIP as MapleCustomCLIP, MaPLe_ATP,
    _get_clones
)
from .coop_mp_re import _load_gpt_descriptions, CrossAttentionAggregator

_tokenizer = _Tokenizer()

TEMPLATE_FILES = {
    "OxfordPets": "pets_prompts_full.json", "OxfordFlowers": "flower_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json", "StanfordCars": "cars_prompts_full.json",
    "Food101": "food_prompts_full.json", "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json", "EuroSAT": "eurosat_prompts_full.json",
    "UCF101": "ucf_prompts_full.json", "Caltech101": "cal_prompts_full.json",
    "ImageNet": "imagenet_prompts_full.json",
}


class CustomCLIP(MapleCustomCLIP):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        mp = cfg.TRAINER.MP_RE
        ctx_dim = clip_model.ln_final.weight.shape[0]
        dtype = clip_model.dtype
        n_aspects = getattr(mp, 'N_ASPECTS', 4)

        self.use_prototype = getattr(mp, 'USE_PROTOTYPE', True)
        if self.use_prototype:
            result = _load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype)
            if result is not None:
                self.register_buffer("desc_features", result[0])
                self.register_buffer("desc_mask", result[1])
                # Cross-attention aggregator for text prototypes
                if n_aspects > 1:
                    self.text_aspect_agg = CrossAttentionAggregator(ctx_dim, n_aspects)
                    self.text_aspect_agg = self.text_aspect_agg.to(dtype)
                self.use_aspect = n_aspects > 1
                # Also keep mean proto as fallback
                mean_proto = result[0].sum(dim=1) / result[1].sum(dim=1, keepdim=True).clamp(min=1)
                mean_proto = mean_proto / mean_proto.norm(dim=-1, keepdim=True)
                self.register_buffer("prototypes", mean_proto)

    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()
        prompts, shared_ctx, deep_txt, deep_vis = self.prompt_learner()
        text_features = self.text_encoder(prompts, tokenized_prompts, deep_txt)
        image_features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_vis, None, None, None, None)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        if self.use_prototype:
            if hasattr(self, 'text_aspect_agg'):
                # Cross-attention: aspect queries attend to GPT descriptions
                aspects, _ = self.text_aspect_agg(self.desc_features)
                proto = aspects.mean(dim=1)
                proto = proto / proto.norm(dim=-1, keepdim=True)
            else:
                proto = self.prototypes
            gate = 0.5  # constant, ablation-proven optimal
            text_features = text_features + gate * proto
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logits = logit_scale * image_features @ text_features.t()
        if self.prompt_learner.training:
            return F.cross_entropy(logits, label)
        return logits


@TRAINER_REGISTRY.register()
class MaPLe_MP_RE(MaPLe_ATP):
    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        cfg.defrost()
        cfg.TRAINER.ATPROMPT.ATT_NUM = 3
        clip_model = load_clip_to_cpu(cfg)
        cfg.TRAINER.ATPROMPT.ATT_NUM = 0
        cfg.freeze()
        if cfg.TRAINER.MAPLE.PREC == "fp32" or cfg.TRAINER.MAPLE.PREC == "amp":
            clip_model.float()
        self.model = CustomCLIP(cfg, classnames, clip_model)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)
        self.model.to(self.device)
        self.optim = build_lr_scheduler.__wrapped__ if False else None
        from dassl.optim import build_optimizer
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.MAPLE.PREC == "amp" else None

    def load_model(self, directory, epoch=None):
        if not directory:
            return
        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)
        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            for k in list(state_dict.keys()):
                if any(x in k for x in ["prototypes", "desc_features", "desc_mask",
                                           "token_prefix", "token_suffix"]):
                    del state_dict[k]
            self._models[name].load_state_dict(state_dict, strict=False)
