import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import json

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
from mpre.enhancement.module import MPREModule
from trainers.base_mp_re import BaseMP_RETrainer

_tokenizer = _Tokenizer()


class CustomCLIP(MapleCustomCLIP):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        mp = cfg.TRAINER.MP_RE
        self.use_prototype = getattr(mp, 'USE_PROTOTYPE', True)

        # ── MP-RE: delegate to standalone module ──
        if self.use_prototype:
            self.mpre = MPREModule(cfg, classnames, clip_model)

    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()
        prompts, shared_ctx, deep_txt, deep_vis = self.prompt_learner()
        text_features = self.text_encoder(prompts, tokenized_prompts, deep_txt)
        image_features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_vis,
                                            None, None, None, None)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        if self.use_prototype:
            text_features = self.mpre.enhance_text_features(text_features)

        logits = logit_scale * image_features @ text_features.t()
        if self.prompt_learner.training:
            return F.cross_entropy(logits, label), image_features
        return logits

    def get_text_prototypes(self, indices=None):
        """Get text prototypes (delegated to mpre)."""
        return self.mpre.get_text_prototypes(indices)

    def get_aspect_prototypes(self, indices=None):
        """Get aspect-specific prototypes (delegated to mpre)."""
        return self.mpre.get_aspect_prototypes(indices)

    def compute_visual_prototype(self, image_features, labels):
        """Per-class mean of image features (delegated to mpre)."""
        return self.mpre.compute_visual_prototype(image_features, labels)


@TRAINER_REGISTRY.register()
class MaPLe_MP_RE(BaseMP_RETrainer, MaPLe_ATP):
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

        from dassl.optim import build_optimizer
        param_groups = self._build_mpre_param_groups(cfg, self.model, prompt_learner_name='model')
        self.optim = build_optimizer(self.model, cfg.OPTIM, param_groups=param_groups)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.MAPLE.PREC == "amp" else None
        self._init_mpre_config(cfg, precision_attr='TRAINER.MAPLE.PREC')

    def before_train(self):
        super().before_train()
        self._init_epoch_losses()

    def forward_backward(self, batch):
        image, label = self._parse_batch_train_mpre(batch)
        model = self.model
        optim = self.optim
        scaler = self.scaler

        prec = self.cfg.TRAINER.MAPLE.PREC
        if prec == "amp":
            with autocast():
                output = model(image, label)
        else:
            output = model(image, label)

        if isinstance(output, tuple):
            ce_loss, img_feat = output[0], output[1]
        else:
            ce_loss = output
            img_feat = None

        total_loss = ce_loss
        infonce_val = None

        if img_feat is not None:
            extra = self._compute_mpre_losses(model, img_feat, label, mpre_attr='mpre')
            if 'infonce' in extra:
                infonce_val = extra['infonce']
                total_loss = total_loss + self.infonce_weight * infonce_val

        if prec == "amp":
            optim.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            optim.zero_grad()
            total_loss.backward()
            optim.step()

        loss_summary = {
            "loss": total_loss.item(),
            "nce": infonce_val.item() if infonce_val is not None else 0.0,
        }

        self._accumulate_epoch_losses(loss_summary, keys=("loss", "nce"))
        return loss_summary

    def after_epoch(self):
        super().after_epoch()
        self._log_epoch_mpre()

    def load_model(self, directory, epoch=None):
        extra_skip = []
        if not hasattr(self.model, 'mpre'):  # defensive: only if mpre exists
            extra_skip = ["desc_features", "desc_mask", "text_prototype_mean", "proto_gate"]

        def _post_load(model, name):
            if hasattr(model, 'mpre'):
                model.mpre.force_mean_proto = True

        is_novel = self.cfg.DATASET.SUBSAMPLE_CLASSES == "new"
        self._load_model_mpre(directory, epoch, self.get_model_names(),
                               extra_skip_keys=extra_skip,
                               post_load_cb=_post_load if is_novel else None)
