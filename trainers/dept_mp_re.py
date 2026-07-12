import os, os.path as osp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from dassl.engine import TRAINER_REGISTRY
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_lr_scheduler, build_optimizer
from .coop_mp_re import CoOp_MP_RE, load_clip_to_cpu, CustomCLIP_RE as BaseCustomCLIP


class FiLM(nn.Module):
    def __init__(self, dim, bias=True):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.has_bias = bias

    def forward(self, x):
        scale = self.scale.unsqueeze(0).type(x.dtype)
        bias = self.bias.unsqueeze(0).type(x.dtype) if self.has_bias else None
        x = scale * x
        if bias is not None:
            x = x + bias
        return x


class CustomCLIP_RE(BaseCustomCLIP):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        self.subsample_classes = cfg.DATASET.SUBSAMPLE_CLASSES
        self.dataset = cfg.DATASET.NAME
        self.lp_cfg = cfg.TRAINER.LINEAR_PROBE
        self.film_cfg = cfg.TRAINER.FILM
        clip_dim = clip_model.text_projection.size(1)

        if self.film_cfg.LINEAR_PROBE:
            self.film_lp_img = FiLM(clip_dim)
            self.film_lp_text = FiLM(clip_dim)

        if (self.subsample_classes == 'base') \
                or (self.subsample_classes == 'all' and 'ImageNet' in self.dataset):
            if self.lp_cfg.TYPE == 'similarity':
                self.linear_probe_proj = nn.Identity()
            elif self.lp_cfg.TYPE == 'linear':
                self.linear_probe_proj = nn.Linear(clip_dim, len(classnames)).type(self.dtype)
        else:
            self.linear_probe_proj = nn.Identity()

        self.use_prototype = True

    def forward(self, img, labels=None):
        if (self.subsample_classes == 'base') \
                or (self.subsample_classes == 'all' and 'ImageNet' in self.dataset):
            return self._forward_base(img, labels)
        return self._forward_new(img)

    def _forward_base(self, img, labels=None):
        text_feats, img_feats = self._forward_feats(img)
        logits = self._forward_logits_similarity(text_feats, img_feats)
        logits_lp, labels_lp = self._forward_logits_linear_probe(text_feats, img_feats, labels)
        # CRITICAL: return (loss, img_feats) tuple during training so trainer can compute MP-RE losses
        if self.prompt_learner.training:
            return self._loss(logits, labels, logits_lp, labels_lp), img_feats
        if not self.lp_cfg.TEST_TIME_FUSION:
            return logits_lp
        return (1 - self.lp_cfg.WEIGHT) * logits + self.lp_cfg.WEIGHT * logits_lp

    def _forward_new(self, img):
        text_feats, img_feats = self._forward_feats(img)
        return self._forward_logits_similarity(text_feats, img_feats)

    def _forward_feats(self, img):
        prompts = self.prompt_learner()
        text_feats = self.text_encoder(prompts, self.tokenized_prompts)
        img_feats = self.image_encoder(img.type(self.dtype))
        return text_feats, img_feats

    def _forward_logits_similarity(self, text_feats, img_feats):
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        text_proto = self.prompt_learner.get_text_prototypes()
        gate = 0.5  # constant, ablation-proven optimal
        text_feats = text_feats + gate * text_proto
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * img_feats @ text_feats.t()

    def _forward_logits_linear_probe(self, text_feats, img_feats, labels):
        if self.film_cfg.LINEAR_PROBE:
            text_feats = self.film_lp_text(text_feats)
            img_feats = self.film_lp_img(img_feats)
        if self.lp_cfg.TYPE == 'similarity':
            return self._forward_logits_similarity(text_feats, img_feats), labels
        if labels is None:
            all_feats, all_labels = img_feats, labels
        else:
            text_feats_lp = text_feats[labels]
            all_feats = torch.cat([text_feats_lp, img_feats])
            all_labels = torch.cat([labels, labels])
        return self.linear_probe_proj(all_feats), all_labels

    def _loss(self, logits, labels, logits_lp, labels_lp):
        loss_cls = F.cross_entropy(logits, labels)
        loss_cls_lp = F.cross_entropy(logits_lp, labels_lp)
        return (1 - self.lp_cfg.WEIGHT) * loss_cls + self.lp_cfg.WEIGHT * loss_cls_lp


@TRAINER_REGISTRY.register()
class DePT_MP_RE(CoOp_MP_RE):
    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        model, optim, scaler = self.model, self.optim, self.scaler
        prec = self.cfg.TRAINER.COOP.PREC

        if prec == "amp":
            with autocast():
                output = model(image, label)
        else:
            output = model(image, label)

        # Handle both output patterns:
        # - _forward_base: returns (loss, img_feat) during training
        # - _forward_new / eval: returns logits tensor directly
        if isinstance(output, tuple):
            total_loss, img_feat = output[0], output[1]
        elif isinstance(output, torch.Tensor):
            total_loss = F.cross_entropy(output, label)
            img_feat = None
        else:
            total_loss = output
            img_feat = None

        # MP-RE extra losses: extract image features from model's internal method
        # to bypass DePT's forward which may not return img_feat during training
        if img_feat is None:
            try:
                _, img_feat = model._forward_feats(image)
            except Exception:
                pass

        infonce_val = None
        div_val = None
        if img_feat is not None and self.use_visual:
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

        loss_summary = {"loss": total_loss.item()}
        if infonce_val is not None:
            loss_summary["nce"] = infonce_val.item()
        if div_val is not None:
            loss_summary["div"] = div_val.item()

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.COOP.PREC == "fp32" or cfg.TRAINER.COOP.PREC == "amp":
            clip_model.float()
        self.model = CustomCLIP_RE(cfg, classnames, clip_model)

        names_to_update = cfg.TRAINER.NAMES_TO_UPDATE
        for name, param in self.model.named_parameters():
            param.requires_grad_(any(nu in name for nu in names_to_update))

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)
        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model, self.optim, self.sched)
        self.scaler = GradScaler() if cfg.TRAINER.COOP.PREC == "amp" else None
        self.mp_cfg = cfg.TRAINER.MP_RE
        self.use_visual = getattr(self.mp_cfg, 'USE_VISUAL', True)
        self.infonce_weight = getattr(self.mp_cfg, 'INFONCE_WEIGHT', 0.1)
        self.aspect_div_weight = getattr(self.mp_cfg, 'ASPECT_DIV_WEIGHT', 0.05)

    def load_model(self, directory, epoch=None):
        if not directory:
            return
        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)
        for name in names:
            if epoch is not None and epoch < 0:
                all_files = os.listdir(osp.join(directory, name))
                all_files = [f for f in all_files if f != 'checkpoint']
                epochs = [int(f.split('-')[-1]) for f in all_files]
                model_file = 'model.pth.tar-' + str(max(epochs))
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
            if self.cfg.DATASET.NAME in ['ImageNetA', 'ImageNetR']:
                from datasets.imagenet import ImageNet
                from dassl.utils import listdir_nohidden
                dataset = self.dm.dataset
                text_file = osp.join(dataset.dataset_dir, "classnames.txt")
                all_folders = ImageNet.read_classnames(text_file).keys()
                TO_BE_IGNORED = ["README.txt"]
                folders = listdir_nohidden(dataset.image_dir, sort=True)
                folders = [f for f in folders if f not in TO_BE_IGNORED]
                is_reserves = [f in folders for f in all_folders]
                state_dict['linear_probe_proj.weight'] = state_dict['linear_probe_proj.weight'][is_reserves]
                state_dict['linear_probe_proj.bias'] = state_dict['linear_probe_proj.bias'][is_reserves]
            self._models[name].load_state_dict(state_dict, strict=False)
