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

_tokenizer = _Tokenizer()

TEMPLATE_FILES = {
    "OxfordPets": "pets_prompts_full.json", "OxfordFlowers": "flower_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json", "StanfordCars": "cars_prompts_full.json",
    "Food101": "food_prompts_full.json", "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json", "EuroSAT": "eurosat_prompts_full.json",
    "UCF101": "ucf_prompts_full.json", "Caltech101": "cal_prompts_full.json",
    "ImageNet": "imagenet_prompts_full.json",
}


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    design_details = {"trainer": 'CoOp', "vision_depth": 0,
                      "language_depth": 0, "vision_ctx": 0, "language_ctx": 0}
    model = clip.build_model(state_dict or model.state_dict(), design_details)
    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class CrossAttentionAggregator(nn.Module):
    def __init__(self, dim, n_aspects=4, n_heads=4):
        super().__init__()
        self.n_aspects = n_aspects
        self.aspect_queries = nn.Parameter(torch.randn(n_aspects, dim) * 0.02)
        head_dim = dim // n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self._dtype_set = False

    def _ensure_dtype(self, proto_feats):
        if not self._dtype_set:
            dt = proto_feats.dtype
            self.aspect_queries.data = self.aspect_queries.data.to(dt)
            self.q_proj = self.q_proj.to(dt)
            self.k_proj = self.k_proj.to(dt)
            self.v_proj = self.v_proj.to(dt)
            self.out_proj = self.out_proj.to(dt)
            self._dtype_set = True

    def forward(self, proto_feats):
        self._ensure_dtype(proto_feats)
        B, N, D = proto_feats.shape
        q = self.aspect_queries.unsqueeze(0).expand(B, -1, -1)
        q = self.q_proj(q).view(B, self.n_aspects, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(proto_feats).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(proto_feats).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, self.n_aspects, D)
        out = self.out_proj(out)
        return out, attn.mean(dim=1)


def _load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype):
    mp = cfg.TRAINER.MP_RE
    ds = cfg.DATASET.NAME
    tf = TEMPLATE_FILES.get(ds)
    if tf is None:
        return None

    # Support single-Q ablation
    if getattr(mp, 'SINGLE_Q', False):
        tf = tf.replace("_full", "_singleQ")

    with open(f"templates/{tf}", "r") as f:
        gpt_dict = json.load(f)

    classnames_fmt = [name.replace("_", " ") for name in classnames]
    tmp_clip = load_clip_to_cpu(cfg).cuda()

    all_desc_features = []
    max_len = 0
    for name in classnames_fmt:
        descs = gpt_dict.get(name, [name])
        descs = descs[:mp.N_PROTO]
        tokens = clip.tokenize(descs).cuda()
        with torch.no_grad():
            feats = tmp_clip.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        all_desc_features.append(feats)
        max_len = max(max_len, feats.shape[0])

    del tmp_clip
    torch.cuda.empty_cache()

    padded = torch.zeros(len(classnames), max_len, ctx_dim, dtype=dtype)
    mask = torch.zeros(len(classnames), max_len, dtype=torch.bool)
    for i, feats in enumerate(all_desc_features):
        n = feats.shape[0]
        padded[i, :n] = feats
        mask[i, :n] = True

    return padded, mask


class ProtoPromptLearner_RE(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        self.mp_cfg = cfg.TRAINER.MP_RE
        self.n_aspects = self.mp_cfg.N_ASPECTS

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

        # Text prototypes: raw GPT description features
        result = _load_gpt_descriptions(cfg, classnames, clip_model, ctx_dim, dtype)
        if result is not None:
            self.register_buffer("desc_features", result[0])
            self.register_buffer("desc_mask", result[1])

        # Multi-aspect aggregator for text prototypes
        if self.n_aspects > 1:
            self.text_aspect_agg = CrossAttentionAggregator(ctx_dim, self.n_aspects)
        self.use_aspect = self.n_aspects > 1

        # Mean text prototype (for regularization)
        if result is not None:
            mean_proto = result[0].sum(dim=1) / result[1].sum(dim=1, keepdim=True).clamp(min=1)
            mean_proto = mean_proto / mean_proto.norm(dim=-1, keepdim=True)
            self.register_buffer("text_prototype_mean", mean_proto)

        # Multi-aspect visual prototype queries
        if self.n_aspects > 1:
            self.visual_aspect_queries = nn.Parameter(torch.randn(self.n_aspects, ctx_dim) * 0.02)
        self.visual_proj = nn.Linear(ctx_dim, ctx_dim)

        # Sigmoid gate
        self.proto_gate = nn.Parameter(torch.zeros(n_cls, 1, dtype=dtype))

        # Learnable fusion weight for text vs visual prototype
        self.alpha_tv = nn.Parameter(torch.tensor(0.5, dtype=dtype))

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        prompts = torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)
        return prompts

    def get_text_prototypes(self, indices=None):
        if self.use_aspect:
            feats = self.desc_features
            mask = self.desc_mask
            if indices is not None:
                feats = feats[indices]
                mask = mask[indices]
            # Cross-attention: aspect queries attend to description features
            aspects, attn = self.text_aspect_agg(feats)
            # Mean over aspects for a single prototype
            proto = aspects.mean(dim=1)
            proto = proto / proto.norm(dim=-1, keepdim=True)
            return proto
        else:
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
        aspects, attn = self.text_aspect_agg(feats)
        aspects = aspects / aspects.norm(dim=-1, keepdim=True)
        return aspects

    def compute_visual_prototype(self, image_features, labels):
        n_cls_in_batch = labels.max().item() + 1
        visual_protos = []
        for c in range(n_cls_in_batch):
            mask = (labels == c)
            if mask.sum() > 0:
                feats = image_features[mask]
                proto = feats.mean(dim=0)
                proto = proto / proto.norm(dim=-1, keepdim=True)
                visual_protos.append(proto)
            else:
                visual_protos.append(torch.zeros(image_features.shape[-1], device=image_features.device))
        return torch.stack(visual_protos)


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

    def info_nce_loss(self, text_proto, visual_proto, temperature=0.07):
        visual_proto = visual_proto.to(text_proto.dtype)
        n = text_proto.shape[0]
        labels = torch.arange(n, device=text_proto.device)
        logits = text_proto @ visual_proto.t() / temperature
        loss_t2v = F.cross_entropy(logits, labels)
        loss_v2t = F.cross_entropy(logits.t(), labels)
        return (loss_t2v + loss_v2t) / 2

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

        if self.use_visual:
            visual_proto = self.model.prompt_learner.compute_visual_prototype(img_feat, label)
            text_proto_for_alignment = self.model.prompt_learner.get_text_prototypes(
                torch.arange(visual_proto.shape[0], device=self.device))

            if visual_proto.shape[0] >= 2:
                infonce = self.info_nce_loss(text_proto_for_alignment, visual_proto)
                total_loss = total_loss + self.infonce_weight * infonce

        if self.model.prompt_learner.use_aspect:
            aspects = self.model.prompt_learner.get_aspect_prototypes()
            div_loss = self.aspect_diversity_loss(aspects)
            total_loss = total_loss + self.aspect_div_weight * div_loss

        self.model_backward_and_update(total_loss)

        loss_summary = {
            "loss": total_loss.item(),
            "ce": ce_loss.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }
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
