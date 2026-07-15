import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
import json

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from torch.cuda.amp import GradScaler, autocast

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

# Shared modules (extracted from this file — see mpre/models/)
from mpre.models.clip_utils import load_clip_to_cpu
from mpre.models.text_encoder import TextEncoder
from mpre.models.cross_attention import CrossAttentionAggregator
from mpre.models.description_loader import load_gpt_descriptions as _load_gpt_descriptions, TEMPLATE_FILES
from mpre.enhancement.losses import info_nce_loss
from mpre.enhancement.module import MPREModule
from trainers.base_mp_re import BaseMP_RETrainer

_tokenizer = _Tokenizer()


class ProtoPromptLearner_RE(nn.Module):
    """CoOp prompt learner with MP-RE enhancement.

    CoOp-specific: learnable context tokens (ctx) + token prefix/suffix.
    MP-RE: delegated to self.mpre (MPREModule) for clean separation.
    """

    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        # ── CoOp prompt construction ──
        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)
        prompt_prefix = " ".join(["X"] * n_ctx)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]

        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

        # ── MP-RE: delegate to standalone module ──
        self.mpre = MPREModule(cfg, classnames, clip_model)

        # Backward-compat aliases (for code that accesses prompt_learner directly)
        self.mp_cfg = cfg.TRAINER.MP_RE
        self.n_aspects = self.mpre.n_aspects

    def forward(self):
        """CoOp prompt construction (unchanged)."""
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prompts = torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)
        return prompts

    # ═══ Delegation to MPREModule (backward-compatible interface) ═══

    @property
    def use_aspect(self):
        return self.mpre.use_aspect

    @property
    def desc_features(self):
        return self.mpre.desc_features

    @property
    def desc_mask(self):
        return self.mpre.desc_mask

    @property
    def proto_gate(self):
        return self.mpre.proto_gate

    @property
    def text_prototype_mean(self):
        return self.mpre.text_prototype_mean

    @property
    def visual_aspect_queries(self):
        return self.mpre.visual_aspect_queries

    @property
    def visual_proj(self):
        return self.mpre.visual_proj

    @property
    def alpha_tv(self):
        return self.mpre.alpha_tv

    def get_text_prototypes(self, indices=None):
        return self.mpre.get_text_prototypes(indices)

    def get_aspect_prototypes(self, indices=None):
        return self.mpre.get_aspect_prototypes(indices)

    def compute_visual_prototype(self, image_features, labels):
        return self.mpre.compute_visual_prototype(image_features, labels)


class CustomCLIP_RE(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = ProtoPromptLearner_RE(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        text_features = self.prompt_learner.mpre.enhance_text_features(text_features)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        if self.prompt_learner.training:
            return logits, text_features, image_features
        return logits


@TRAINER_REGISTRY.register()
class CoOp_MP_RE(BaseMP_RETrainer, TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.COOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.COOP.PREC == "fp32" or cfg.TRAINER.COOP.PREC == "amp":
            clip_model.float()

        print("Building MP-RE CLIP")
        self.model = CustomCLIP_RE(cfg, classnames, clip_model)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)

        param_groups = self._build_mpre_param_groups(cfg, self.model.prompt_learner,
                                                      has_gate_params=True)
        self.optim = build_optimizer(self.model.prompt_learner, cfg.OPTIM,
                                     param_groups=param_groups)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model.prompt_learner, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.COOP.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

        self._init_mpre_config(cfg, precision_attr='TRAINER.COOP.PREC')

    def build_data_loader(self):
        return super().build_data_loader()

    def before_train(self):
        super().before_train()
        self._init_epoch_losses()

    def forward_backward(self, batch):
        image, label = self._parse_batch_train_mpre(batch)

        prec = self.cfg.TRAINER.COOP.PREC
        if prec == "amp":
            with autocast():
                output, text_feat, img_feat = self.model(image)
                ce_loss = F.cross_entropy(output, label)
        else:
            output, text_feat, img_feat = self.model(image)
            ce_loss = F.cross_entropy(output, label)

        total_loss = ce_loss
        infonce_val = None

        extra = self._compute_mpre_losses(self.model, img_feat, label)
        if 'infonce' in extra:
            infonce_val = extra['infonce']
            total_loss = total_loss + self.infonce_weight * infonce_val

        self.model_backward_and_update(total_loss)

        loss_summary = {
            "loss": total_loss.item(),
            "ce": ce_loss.item(),
            "acc": compute_accuracy(output, label)[0].item(),
            "nce": infonce_val.item() if infonce_val is not None else 0.0,
        }

        self._accumulate_epoch_losses(loss_summary)
        return loss_summary

    def after_epoch(self):
        super().after_epoch()
        self._log_epoch_mpre()

    def parse_batch_train(self, batch):
        return self._parse_batch_train_mpre(batch)

    def load_model(self, directory, epoch=None):
        self._load_model_mpre(directory, epoch, self.get_model_names())
