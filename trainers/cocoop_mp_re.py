import os.path as osp
from collections import OrderedDict
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import numpy as np

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from .coop_mp_re import (
    load_clip_to_cpu, TextEncoder, _load_gpt_descriptions, CrossAttentionAggregator,
    TEMPLATE_FILES
)

_tokenizer = _Tokenizer()


class ProtoPromptLearner_RE(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.COCOOP.N_CTX
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        vis_dim = clip_model.visual.output_dim
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize

        self.mp_cfg = cfg.TRAINER.MP_RE
        self.n_aspects = self.mp_cfg.N_ASPECTS

        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)
        prompt_prefix = " ".join(["X"] * n_ctx)

        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, vis_dim // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(vis_dim // 16, ctx_dim))
        ]))
        if cfg.TRAINER.COCOOP.PREC == "fp16":
            self.meta_net.half()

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

        result = _load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype)
        if result is not None:
            self.register_buffer("desc_features", result[0])
            self.register_buffer("desc_mask", result[1])

        if self.n_aspects > 1:
            self.text_aspect_agg = CrossAttentionAggregator(ctx_dim, self.n_aspects)
        self.use_aspect = self.n_aspects > 1

        if result is not None:
            mean_proto = result[0].sum(dim=1) / result[1].sum(dim=1, keepdim=True).clamp(min=1)
            mean_proto = mean_proto / mean_proto.norm(dim=-1, keepdim=True)
            self.register_buffer("text_prototype_mean", mean_proto)

        # Gate removed — using constant 0.5 (ablation-proven optimal)

        if cfg.TRAINER.COCOOP.PREC == "fp16":
            if hasattr(self, 'text_aspect_agg'):
                self.text_aspect_agg = self.text_aspect_agg.half()

    def construct_prompts(self, prefix, ctx, suffix):
        return torch.cat([prefix, ctx, suffix], dim=1)

    def forward(self, im_features):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx
        bias = self.meta_net(im_features)
        bias = bias.unsqueeze(1)
        ctx = ctx.unsqueeze(0)
        ctx_shifted = ctx + bias

        prompts = []
        for idx, cs_i in enumerate(ctx_shifted):
            ci = cs_i.unsqueeze(0).expand(self.n_cls, -1, -1)
            pts = self.construct_prompts(prefix, ci, suffix)
            prompts.append(pts)
        return torch.stack(prompts)

    def get_text_prototypes(self, indices=None):
        if self.use_aspect:
            feats = self.desc_features
            if indices is not None:
                feats = feats[indices]
            aspects, _ = self.text_aspect_agg(feats)
            proto = aspects.mean(dim=1)
            return proto / proto.norm(dim=-1, keepdim=True)
        proto = self.text_prototype_mean
        if indices is not None:
            proto = proto[indices]
        return proto

    def get_aspect_prototypes(self, indices=None):
        if not self.use_aspect:
            proto = self.get_text_prototypes(indices)
            return proto.unsqueeze(1)
        feats = self.desc_features
        if indices is not None:
            feats = feats[indices]
        aspects, _ = self.text_aspect_agg(feats)
        return aspects / aspects.norm(dim=-1, keepdim=True)

    def compute_visual_prototype(self, image_features, labels):
        """Per-class mean of image features for classes present in batch. L2-normalized."""
        import torch.nn.functional as F
        unique_labels = labels.unique()
        prototypes = []
        for lbl in unique_labels:
            mask = labels == lbl
            prototypes.append(image_features[mask].mean(dim=0))
        prototypes = torch.stack(prototypes)
        return F.normalize(prototypes, dim=-1)



class CustomCLIP_RE(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = ProtoPromptLearner_RE(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        prompts = self.prompt_learner(image_features)
        logits = []
        for pts_i, imf_i in zip(prompts, image_features):
            text_features = self.text_encoder(pts_i, tokenized_prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            text_proto = self.prompt_learner.get_text_prototypes()
            gate = 0.5  # constant, ablation-proven optimal
            text_features = text_features + gate * text_proto
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            l_i = logit_scale * imf_i @ text_features.t()
            logits.append(l_i)
        logits = torch.stack(logits)

        if self.prompt_learner.training:
            return F.cross_entropy(logits, label), logits, image_features

        return logits


@TRAINER_REGISTRY.register()
class CoCoOp_MP_RE(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.COCOOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.COCOOP.PREC == "fp32" or cfg.TRAINER.COCOOP.PREC == "amp":
            clip_model.float()
        self.model = CustomCLIP_RE(cfg, classnames, clip_model)

        for name, param in self.model.named_parameters():
            if "prompt_learner" not in name:
                param.requires_grad_(False)

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model.prompt_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model.prompt_learner, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.COCOOP.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            self.model = nn.DataParallel(self.model)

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
        model, optim, scaler = self.model, self.optim, self.scaler
        prec = self.cfg.TRAINER.COCOOP.PREC

        if prec == "amp":
            with autocast():
                loss, logits, img_feat = model(image, label)
        else:
            loss, logits, img_feat = model(image, label)

        total_loss = loss

        # MP-RE extra losses
        infonce_val = None
        div_val = None
        if self.use_visual:
            visual_proto = model.prompt_learner.compute_visual_prototype(img_feat, label)
            text_proto_for_alignment = model.prompt_learner.get_text_prototypes(
                torch.arange(visual_proto.shape[0], device=self.device))
            if visual_proto.shape[0] >= 2:
                from mpre.enhancement.losses import info_nce_loss
                infonce_val = info_nce_loss(text_proto_for_alignment, visual_proto)
                total_loss = total_loss + self.infonce_weight * infonce_val

        if model.prompt_learner.use_aspect:
            div_type = getattr(self.mp_cfg, 'DIV_TYPE', 'proto_lvl')
            if div_type == 'proto_lvl' and hasattr(model.prompt_learner, 'desc_features'):
                div_input = model.prompt_learner.desc_features
            else:
                div_input = model.prompt_learner.get_aspect_prototypes()
            div_val = self.aspect_diversity_loss(div_input)
            total_loss = total_loss + self.aspect_div_weight * div_val

        optim.zero_grad()
        total_loss.backward()
        optim.step()

        loss_summary = {"loss": total_loss.item(), "ce": loss.item()}
        if infonce_val is not None:
            loss_summary["nce"] = infonce_val.item()
        if div_val is not None:
            loss_summary["div"] = div_val.item()

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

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
                if any(x in k for x in ["token_prefix", "token_suffix", "desc_features",
                                          "desc_mask", "text_prototype_mean", "proto_gate",
                                          "text_aspect_agg", "visual_aspect_queries",
                                          "visual_proj", "alpha_tv"]):
                    del state_dict[k]
            self._models[name].load_state_dict(state_dict, strict=False)
