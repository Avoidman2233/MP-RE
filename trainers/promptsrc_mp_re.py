import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import json
import numpy as np
from collections import defaultdict

from dassl.engine import TRAINER_REGISTRY
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_lr_scheduler, build_optimizer

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from .promptsrc import (
    load_clip_to_cpu, TextEncoder, VLPromptLearner,
    CustomCLIP as PSRCCustomCLIP, PromptSRC
)
from .coop_mp_re import _load_gpt_descriptions, CrossAttentionAggregator, TEMPLATE_FILES

_tokenizer = _Tokenizer()


class CustomCLIP(PSRCCustomCLIP):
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
                if n_aspects > 1:
                    self.text_aspect_agg = CrossAttentionAggregator(ctx_dim, n_aspects)
                    self.text_aspect_agg = self.text_aspect_agg.to(dtype)
                self.use_aspect = n_aspects > 1
                mean_proto = result[0].sum(dim=1) / result[1].sum(dim=1, keepdim=True).clamp(min=1)
                mean_proto = mean_proto / mean_proto.norm(dim=-1, keepdim=True)
                self.register_buffer("prototypes", mean_proto)

    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, tokenized_prompts)
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        if self.use_prototype:
            if hasattr(self, 'text_aspect_agg'):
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
            fixed_embeddings = self.prompt_learner.fixed_embeddings
            fixed_embeddings = fixed_embeddings / fixed_embeddings.norm(dim=-1, keepdim=True)
            with torch.no_grad():
                zero_shot_features = self.prompt_learner.ZS_image_encoder(image.type(self.dtype))
                zero_shot_features = zero_shot_features / zero_shot_features.norm(dim=-1, keepdim=True)
                zero_shot_logits = logit_scale * zero_shot_features.cuda() @ fixed_embeddings.half().cuda().t()
            return F.cross_entropy(logits, label), text_features, fixed_embeddings, zero_shot_features, \
                   image_features, zero_shot_logits, logits
        return logits


@TRAINER_REGISTRY.register()
class PromptSRC_MP_RE(PromptSRC):
    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.PROMPTSRC.PREC == "fp32" or cfg.TRAINER.PROMPTSRC.PREC == "amp":
            clip_model.float()
        self.model = CustomCLIP(cfg, classnames, clip_model)
        self.model.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.model.n_cls = len(classnames)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad: enabled.add(name)
        print(f"Parameters to be updated: {enabled}")
        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)
        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("VLPromptLearner", self.model, self.optim, self.sched)
        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.step_counter = 1
        N = cfg.OPTIM.MAX_EPOCH
        gauss = self.get_gauss(cfg.TRAINER.PROMPTSRC.GPA_MEAN, cfg.TRAINER.PROMPTSRC.GPA_STD)
        self.gauss = np.array([gauss(a) for a in range(1, N + 1)])
        self.gauss = self.gauss / sum(self.gauss)
        self.scaler = GradScaler() if cfg.TRAINER.PROMPTSRC.PREC == "amp" else None
        self.previous_model_gpa = None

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
