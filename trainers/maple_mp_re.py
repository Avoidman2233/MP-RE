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

        # Separate param groups: prompt_learner → full LR, mpre → reduced LR
        ctx_params = []
        mpre_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if '.mpre.' in name:
                mpre_params.append(param)
            else:
                ctx_params.append(param)

        from dassl.optim import build_optimizer
        mpre_lr_ratio = getattr(cfg.TRAINER.MP_RE, 'MPRE_LR_RATIO', 0.1)
        mpre_wd = getattr(cfg.TRAINER.MP_RE, 'MPRE_WEIGHT_DECAY', cfg.OPTIM.WEIGHT_DECAY)
        param_groups = [
            {"params": ctx_params},
            {"params": mpre_params, "lr": cfg.OPTIM.LR * mpre_lr_ratio,
             "weight_decay": mpre_wd},
        ]
        self.optim = build_optimizer(self.model, cfg.OPTIM, param_groups=param_groups)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.MAPLE.PREC == "amp" else None
        self.mp_cfg = cfg.TRAINER.MP_RE
        self.use_visual = getattr(self.mp_cfg, 'USE_VISUAL', True)
        self.infonce_weight = getattr(self.mp_cfg, 'INFONCE_WEIGHT', 0.1)

    def before_train(self):
        super().before_train()
        self.epoch_losses = {}

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        model = self.model
        optim = self.optim
        scaler = self.scaler

        prec = self.cfg.TRAINER.MAPLE.PREC
        if prec == "amp":
            with autocast():
                output = model(image, label)
        else:
            output = model(image, label)

        # Model returns (ce_loss, image_features) during training
        if isinstance(output, tuple):
            ce_loss, img_feat = output[0], output[1]
        else:
            ce_loss = output
            img_feat = None

        total_loss = ce_loss
        infonce_val = None

        if img_feat is not None and self.use_visual:
            extra = model.mpre.compute_extra_losses(img_feat, img_feat, label)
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

        # Accumulate for epoch-level averaging
        for k in ("loss", "nce"):
            if k not in self.epoch_losses:
                self.epoch_losses[k] = []
            self.epoch_losses[k].append(loss_summary[k])

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

    def after_epoch(self):
        super().after_epoch()
        if self.epoch_losses:
            epoch_num = self.epoch + 1
            avg = {k: sum(v)/len(v) for k, v in self.epoch_losses.items() if v}
            parts = "  ".join(f"{k}: {avg[k]:.4f}" for k in sorted(avg.keys()))
            print(f"Epoch [{epoch_num}/{self.max_epoch}] avg  {parts}", flush=True)
            self.epoch_losses = {}

    def load_model(self, directory, epoch=None):
        if not directory:
            return
        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        is_novel_eval = self.cfg.DATASET.SUBSAMPLE_CLASSES == "new"

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]

            # Always skip: class-specific buffers regenerated from templates
            skip_keys = ["token_prefix", "token_suffix"]
            if hasattr(self.model, 'mpre'):
                skip_keys.extend(["desc_features", "desc_mask",
                                  "text_prototype_mean", "proto_gate"])

            # For novel eval: skip cross-attention weights (mean proto generalizes better)
            if is_novel_eval:
                skip_keys.append("text_aspect_agg")

            for k in list(state_dict.keys()):
                if any(x in k for x in skip_keys):
                    del state_dict[k]

            print(f"Loading weights to {name} from \"{model_path}\""
                  f"{' [novel mode: mean proto]' if is_novel_eval else ''}")
            self._models[name].load_state_dict(state_dict, strict=False)

            # For novel eval: use mean prototype
            if is_novel_eval and hasattr(self._models[name], 'mpre'):
                self._models[name].mpre.force_mean_proto = True
