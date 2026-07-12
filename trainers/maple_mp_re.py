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
                aspects, _ = self.text_aspect_agg(self.desc_features)
                proto = aspects.mean(dim=1)
                proto = proto / proto.norm(dim=-1, keepdim=True)
            else:
                proto = self.prototypes
            gate = 0.5
            text_features = text_features + gate * proto
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logits = logit_scale * image_features @ text_features.t()
        if self.prompt_learner.training:
            return F.cross_entropy(logits, label), image_features
        return logits

    def get_text_prototypes(self, indices=None):
        """Get text prototypes (cross-attn aggregation or mean)."""
        if hasattr(self, 'text_aspect_agg'):
            aspects, _ = self.text_aspect_agg(self.desc_features)
            proto = aspects.mean(dim=1)
        else:
            proto = self.prototypes
        if indices is not None:
            proto = proto[indices]
        return proto / proto.norm(dim=-1, keepdim=True)

    def get_aspect_prototypes(self, indices=None):
        """Get aspect-specific prototypes."""
        if not hasattr(self, 'text_aspect_agg'):
            proto = self.get_text_prototypes(indices)
            return proto.unsqueeze(1)
        feats = self.desc_features
        if indices is not None:
            feats = feats[indices]
        aspects, _ = self.text_aspect_agg(feats)
        return aspects / aspects.norm(dim=-1, keepdim=True)

    def compute_visual_prototype(self, image_features, labels):
        """Per-class mean of image features."""
        import torch.nn.functional as F
        unique_labels = labels.unique()
        prototypes = []
        for lbl in unique_labels:
            mask = labels == lbl
            prototypes.append(image_features[mask].mean(dim=0))
        prototypes = torch.stack(prototypes)
        return F.normalize(prototypes, dim=-1)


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
        self.mp_cfg = cfg.TRAINER.MP_RE
        self.use_visual = getattr(self.mp_cfg, 'USE_VISUAL', True)
        self.infonce_weight = getattr(self.mp_cfg, 'INFONCE_WEIGHT', 0.1)
        self.aspect_div_weight = getattr(self.mp_cfg, 'ASPECT_DIV_WEIGHT', 0.05)

    def aspect_diversity_loss(self, aspects):
        """Diversity loss — delegates to shared implementation."""
        from mpre.enhancement.losses import aspect_diversity_loss
        return aspect_diversity_loss(aspects, self.mp_cfg.DIV_TYPE, self.mp_cfg.DIV_TEMP)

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

        # MP-RE extra losses
        infonce_val = None
        div_val = None
        if img_feat is not None and self.use_visual:
            visual_proto = model.compute_visual_prototype(img_feat, label)
            text_proto_for_alignment = model.get_text_prototypes(
                torch.arange(visual_proto.shape[0], device=self.device))
            if visual_proto.shape[0] >= 2:
                from mpre.enhancement.losses import info_nce_loss
                infonce_val = info_nce_loss(text_proto_for_alignment, visual_proto)
                total_loss = total_loss + self.infonce_weight * infonce_val

        if model.use_aspect:
            div_type = getattr(self.mp_cfg, 'DIV_TYPE', 'proto_lvl')
            if div_type == 'proto_lvl' and hasattr(model, 'desc_features'):
                div_input = model.desc_features
            else:
                div_input = model.get_aspect_prototypes()
            div_val = self.aspect_diversity_loss(div_input)
            total_loss = total_loss + self.aspect_div_weight * div_val

        if prec == "amp":
            optim.zero_grad()
            scaler.scale(total_loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            optim.zero_grad()
            total_loss.backward()
            optim.step()

        loss_summary = {"loss": total_loss.item()}
        if infonce_val is not None:
            loss_summary["nce"] = infonce_val.item()
        if div_val is not None:
            loss_summary["div"] = div_val.item()

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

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
