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

        text_proto = self.prompt_learner.get_text_prototypes()
        gate = torch.sigmoid(self.prompt_learner.proto_gate)
        text_features = text_features + gate * text_proto
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        if self.prompt_learner.training:
            return logits, text_features, image_features
        return logits


@TRAINER_REGISTRY.register()
class CoOp_MP_RE(TrainerX):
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
        self.optim = build_optimizer(self.model.prompt_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model.prompt_learner, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.COOP.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

        self.mp_cfg = cfg.TRAINER.MP_RE
        self.use_visual = getattr(self.mp_cfg, 'USE_VISUAL', True)
        self.infonce_weight = getattr(self.mp_cfg, 'INFONCE_WEIGHT', 0.1)
        self.aspect_div_weight = getattr(self.mp_cfg, 'ASPECT_DIV_WEIGHT', 0.05)

    def build_data_loader(self):
        return super().build_data_loader()

    def aspect_diversity_loss(self, aspects):
        """Diversity loss — supports multiple formulations via DIV_TYPE config.

        DIV_TYPE options:
          'abs_cos'   (default/original): mean absolute cosine similarity
          'sq_cos'    : mean squared cosine (penalizes high sim harder)
          'proto_lvl' : operate on prototype-level (N_PROTO×N_PROTO instead of aspect-level)
          'von_neumann': spectral entropy (maximize effective rank)
          'max_suppress': penalize only the most similar pair
          'contrastive': InfoNCE-style push between aspects
        """
        n_cls, n_asp, dim = aspects.shape
        div_type = getattr(self.mp_cfg, 'DIV_TYPE', 'abs_cos')

        if div_type == 'abs_cos':
            sim = aspects @ aspects.transpose(-1, -2)
            mask = 1 - torch.eye(n_asp, device=aspects.device).unsqueeze(0)
            return (sim * mask).abs().mean()

        elif div_type == 'sq_cos':
            sim = aspects @ aspects.transpose(-1, -2)
            mask = 1 - torch.eye(n_asp, device=aspects.device).unsqueeze(0)
            return (sim * mask).pow(2).mean()

        elif div_type == 'proto_lvl':
            # Operate on raw GPT description features (N_PROTO per class)
            protos = self.model.prompt_learner.desc_features  # (n_cls, N_PROTO, dim)
            protos_n = F.normalize(protos, dim=-1)
            n_proto = protos_n.shape[1]
            sim = protos_n @ protos_n.transpose(-1, -2)
            mask = 1 - torch.eye(n_proto, device=protos_n.device).unsqueeze(0)
            return (sim * mask).abs().mean()

        elif div_type == 'von_neumann':
            # Maximize effective rank via spectral entropy on raw desc features
            protos = self.model.prompt_learner.desc_features
            protos_n = F.normalize(protos, dim=-1)
            n_cls_actual = protos_n.shape[0]
            gram = protos_n @ protos_n.transpose(-1, -2)  # (n_cls, N, N)
            losses = []
            for c in range(n_cls_actual):
                S = torch.linalg.svdvals(gram[c].float())  # SVD requires fp32
                S = S / (S.sum() + 1e-8)
                entropy = -(S * torch.log(S + 1e-8)).sum()
                losses.append(-entropy)
            return torch.stack(losses).mean()

        elif div_type == 'max_suppress':
            sim = aspects @ aspects.transpose(-1, -2)
            mask = 1 - torch.eye(n_asp, device=aspects.device).unsqueeze(0)
            sim_masked = sim * mask + mask * (-1e9)  # diag → -inf
            return sim_masked.max(dim=-1)[0].mean()  # only worst pair

        elif div_type == 'contrastive':
            # InfoNCE-style: each aspect is a "class", push aspects apart
            aspects_n = F.normalize(aspects, dim=-1)  # (n_cls, n_asp, dim)
            temperature = getattr(self.mp_cfg, 'DIV_TEMP', 0.1)
            loss = 0.0
            for c in range(n_cls):
                logits = aspects_n[c] @ aspects_n[c].t() / temperature  # (n_asp, n_asp)
                labels = torch.arange(n_asp, device=aspects_n.device)
                loss += F.cross_entropy(logits, labels)
            return loss / n_cls

        else:
            raise ValueError(f"Unknown DIV_TYPE: {div_type}")

    def before_train(self):
        super().before_train()
        self.epoch_losses = {}  # accumulated per epoch

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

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
        div_loss_val = None

        if self.use_visual:
            visual_proto = self.model.prompt_learner.compute_visual_prototype(img_feat, label)
            text_proto_for_alignment = self.model.prompt_learner.get_text_prototypes(
                torch.arange(visual_proto.shape[0], device=self.device))
            if visual_proto.shape[0] >= 2:
                infonce_val = info_nce_loss(text_proto_for_alignment, visual_proto)
                total_loss = total_loss + self.infonce_weight * infonce_val

        if self.model.prompt_learner.use_aspect:
            div_type = getattr(self.mp_cfg, 'DIV_TYPE', 'proto_lvl')
            if div_type == 'proto_lvl' and hasattr(self.model.prompt_learner, 'desc_features'):
                div_input = self.model.prompt_learner.desc_features
            else:
                div_input = self.model.prompt_learner.get_aspect_prototypes()
            div_loss_val = self.aspect_diversity_loss(div_input)
            total_loss = total_loss + self.aspect_div_weight * div_loss_val

        self.model_backward_and_update(total_loss)

        loss_summary = {
            "loss": total_loss.item(),
            "ce": ce_loss.item(),
            "acc": compute_accuracy(output, label)[0].item(),
            "nce": infonce_val.item() if infonce_val is not None else 0.0,
            "div": div_loss_val.item() if div_loss_val is not None else 0.0,
        }

        # Accumulate for epoch-level averaging
        for k in ("loss", "ce", "nce", "div"):
            if k not in self.epoch_losses:
                self.epoch_losses[k] = []
            self.epoch_losses[k].append(loss_summary[k])

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

    def after_epoch(self):
        super().after_epoch()
        if self.epoch_losses:
            epoch_num = self.epoch + 1  # human-readable (1-indexed, matches batch-level print)
            avg = {k: sum(v)/len(v) for k, v in self.epoch_losses.items() if v}
            parts = "  ".join(f"{k}: {avg[k]:.4f}" for k in sorted(avg.keys()))
            print(f"Epoch [{epoch_num}/{self.max_epoch}] avg  {parts}", flush=True)

            # Save structured epoch-level log
            record = {"epoch": epoch_num}
            record.update({k: round(v, 6) for k, v in avg.items()})
            log_path = osp.join(self.output_dir, "loss_per_epoch.json")
            data = []
            if osp.exists(log_path):
                try:
                    with open(log_path) as f:
                        data = json.load(f)
                except (json.JSONDecodeError, IOError):
                    data = []
            data.append(record)
            with open(log_path, "w") as f:
                json.dump(data, f, indent=2)

            self.epoch_losses = {}

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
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
                                          "desc_mask", "text_prototype_mean", "proto_gate"]):
                    del state_dict[k]
            print("Loading weights to {} from \"{}\"".format(name, model_path))
            self._models[name].load_state_dict(state_dict, strict=False)
