"""
MP-RE-H: Hard-Negative Prototype Contrastive for Fine-Grained
Extends CoOp_MP_RE with hard-negative mining in InfoNCE loss.
"""
import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

from dassl.engine import TRAINER_REGISTRY
from dassl.utils import load_checkpoint
from .coop_mp_re import (
    CoOp_MP_RE, load_clip_to_cpu, CustomCLIP_RE, ProtoPromptLearner_RE,
    TextEncoder, CrossAttentionAggregator, _load_gpt_descriptions, TEMPLATE_FILES
)


class ProtoPromptLearner_RE_H(ProtoPromptLearner_RE):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        self.hard_K = cfg.TRAINER.MP_RE.HARD_K
        self.hard_margin = cfg.TRAINER.MP_RE.HARD_MARGIN


class CustomCLIP_RE_H(CustomCLIP_RE):
    pass


@TRAINER_REGISTRY.register()
class CoOp_MP_RE_H(CoOp_MP_RE):
    """
    MP-RE-H: Prototype with hard-negative mining for fine-grained datasets.
    Adds margin-based contrastive loss on the K most visually confusable classes.
    """

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.COOP.PREC == "fp32" or cfg.TRAINER.COOP.PREC == "amp":
            clip_model.float()

        self.model = CustomCLIP_RE_H(cfg, classnames, clip_model)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        if cfg.MODEL.INIT_WEIGHTS:
            from dassl.utils import load_pretrained_weights
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        from dassl.optim import build_optimizer, build_lr_scheduler
        self.optim = build_optimizer(self.model.prompt_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model.prompt_learner, self.optim, self.sched)

        from torch.cuda.amp import GradScaler
        self.scaler = GradScaler() if cfg.TRAINER.COOP.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            self.model = nn.DataParallel(self.model)

        self.mp_cfg = cfg.TRAINER.MP_RE
        self.use_visual = getattr(self.mp_cfg, 'USE_VISUAL', True)
        self.infonce_weight = getattr(self.mp_cfg, 'INFONCE_WEIGHT', 0.1)
        self.aspect_div_weight = getattr(self.mp_cfg, 'ASPECT_DIV_WEIGHT', 0.05)
        self.hard_K = getattr(self.mp_cfg, 'HARD_K', 3)
        self.hard_margin = getattr(self.mp_cfg, 'HARD_MARGIN', 0.3)
        self.hard_weight = getattr(self.mp_cfg, 'HARD_WEIGHT', 0.05)

    def hard_negative_loss(self, text_proto, visual_proto):
        N = text_proto.shape[0]
        K = min(self.hard_K, N - 1)
        if K <= 0 or N < 2:
            return torch.tensor(0.0, device=self.device)

        # Find K most visually confusable classes per class
        with torch.no_grad():
            sim_vv = visual_proto @ visual_proto.t()
            sim_vv.fill_diagonal_(-1)
            _, hardest = sim_vv.topk(K, dim=1)

        loss = torch.tensor(0.0, device=self.device)
        count = 0
        for i in range(N):
            pos_sim = (text_proto[i] * visual_proto[i]).sum()
            for j in hardest[i]:
                neg_sim = (text_proto[i] * visual_proto[j]).sum()
                loss = loss + F.relu(neg_sim - pos_sim + self.hard_margin)
                count += 1

        return loss / max(count, 1)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        prec = self.cfg.TRAINER.COOP.PREC
        if prec == "amp":
            with torch.cuda.amp.autocast():
                output, text_feat, img_feat = self.model(image)
                ce_loss = F.cross_entropy(output, label)
        else:
            output, text_feat, img_feat = self.model(image)
            ce_loss = F.cross_entropy(output, label)

        total_loss = ce_loss

        if self.use_visual:
            visual_proto = self.model.prompt_learner.compute_visual_prototype(img_feat, label)
            text_proto = self.model.prompt_learner.get_text_prototypes(
                torch.arange(visual_proto.shape[0], device=self.device))

            if visual_proto.shape[0] >= 2:
                infonce = self.info_nce_loss(text_proto, visual_proto)
                total_loss = total_loss + self.infonce_weight * infonce

                hard_loss = self.hard_negative_loss(text_proto, visual_proto)
                total_loss = total_loss + self.hard_weight * hard_loss

        if self.model.prompt_learner.use_aspect:
            aspects = self.model.prompt_learner.get_aspect_prototypes()
            div_loss = self.aspect_diversity_loss(aspects)
            total_loss = total_loss + self.aspect_div_weight * div_loss

        self.model_backward_and_update(total_loss)

        loss_summary = {
            "loss": total_loss.item(),
            "ce": ce_loss.item(),
            "acc": torch.true_divide((output.argmax(1) == label).sum(), len(label)).item(),
        }
        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary
