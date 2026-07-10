import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import json
from collections import defaultdict

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
}

TEMPLATE_FILES = {
    "OxfordPets": "pets_prompts_full.json",
    "OxfordFlowers": "flower_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json",
    "StanfordCars": "cars_prompts_full.json",
    "Food101": "food_prompts_full.json",
    "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json",
    "EuroSAT": "eurosat_prompts_full.json",
    "UCF101": "ucf_prompts_full.json",
    "Caltech101": "cal_prompts_full.json",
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


def _load_gpt_prototypes(cfg, classnames, clip_model, ctx_dim, dtype):
    mp = cfg.TRAINER.METAPROTO
    ds = cfg.DATASET.NAME
    tf = TEMPLATE_FILES.get(ds)
    if tf is None:
        return torch.zeros(len(classnames), ctx_dim, dtype=dtype)

    with open(f"templates/{tf}", "r") as f:
        gpt_dict = json.load(f)

    classnames_fmt = [name.replace("_", " ") for name in classnames]
    tmp_clip = load_clip_to_cpu(cfg).cuda()

    protos = []
    for name in classnames_fmt:
        descs = gpt_dict.get(name, [name])
        descs = descs[:mp.N_PROTO]
        tokens = clip.tokenize(descs).cuda()
        with torch.no_grad():
            feats = tmp_clip.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        proto = feats.mean(dim=0)
        proto = proto / proto.norm()
        protos.append(proto)

    del tmp_clip
    torch.cuda.empty_cache()
    return torch.stack(protos)


class ProtoPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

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
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

        self.use_prototype = getattr(cfg.TRAINER.METAPROTO, 'USE_PROTOTYPE', True)
        if self.use_prototype:
            prototypes = _load_gpt_prototypes(cfg, classnames, clip_model, ctx_dim, dtype)
            self.register_buffer("prototypes", prototypes)

        self.proto_weight = nn.Parameter(torch.zeros(n_cls, 1, dtype=dtype))

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = torch.cat([prefix, ctx, suffix], dim=1)
        return prompts

    def get_prototypes(self, indices=None):
        if indices is not None:
            return self.prototypes[indices]
        return self.prototypes


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = ProtoPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.use_prototype = self.prompt_learner.use_prototype

    def forward(self, image, return_feats=False):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        if self.use_prototype:
            proto_feats = self.prompt_learner.get_prototypes()
            gate = torch.sigmoid(self.prompt_learner.proto_weight)
            text_features = text_features + gate * proto_feats
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        if return_feats:
            return logits, text_features
        return logits


@TRAINER_REGISTRY.register()
class CoOp_MetaProto(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.COOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.COOP.PREC == "fp32" or cfg.TRAINER.COOP.PREC == "amp":
            clip_model.float()

        print("Building MetaProto CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in image/text encoders")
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

        self.mp_cfg = cfg.TRAINER.METAPROTO
        self.use_episodic = getattr(self.mp_cfg, 'USE_EPISODIC', False)
        self._support_cache = None

    def _load_support_images(self):
        if self._support_cache is not None:
            return self._support_cache
        all_images, all_labels = [], []
        self.model.eval()
        for batch in self.train_loader_x:
            img = batch["img"].to(self.device)
            label = batch["label"].to(self.device)
            all_images.append(img)
            all_labels.append(label)
        self._support_cache = (torch.cat(all_images, dim=0), torch.cat(all_labels, dim=0))
        return self._support_cache

    def _sample_episode(self, all_images, all_labels):
        mp = self.mp_cfg
        N = mp.N_WAY
        K = mp.K_SHOT
        Q = mp.N_QUERY

        unique_labels = all_labels.unique()
        if len(unique_labels) < N:
            N = len(unique_labels)
        perm = torch.randperm(len(unique_labels))
        episode_classes = unique_labels[perm[:N]]

        support_imgs, support_lbls = [], []
        query_imgs, query_lbls = [], []
        cls_map = {c.item(): i for i, c in enumerate(episode_classes)}

        for c in episode_classes:
            idx = torch.where(all_labels == c)[0]
            pid = torch.randperm(len(idx))
            sidx = idx[pid[:K]]
            qidx = idx[pid[K:K + Q]]

            support_imgs.append(all_images[sidx])
            support_lbls.extend([cls_map[c.item()]] * len(sidx))
            query_imgs.append(all_images[qidx])
            query_lbls.extend([cls_map[c.item()]] * len(qidx))

        return {
            's_images': torch.cat(support_imgs, dim=0),
            's_labels': torch.tensor(support_lbls, device=self.device),
            'q_images': torch.cat(query_imgs, dim=0),
            'q_labels': torch.tensor(query_lbls, device=self.device),
            'classes': episode_classes.to(self.device),
        }

    def _task_augment(self, images):
        if not getattr(self.mp_cfg, 'TASK_AUG', False):
            return images
        aug = np.random.choice(['none', 'flip', 'jitter'])
        if aug == 'flip':
            return torch.flip(images, dims=[-1])
        if aug == 'jitter':
            noise = torch.randn_like(images) * 0.02
            return torch.clamp(images + noise, 0, 1)
        return images

    def forward_backward_episode(self, episode):
        mp = self.mp_cfg
        s_im = episode['s_images']
        q_im = episode['q_images']
        q_lb = episode['q_labels']
        ep_classes = episode['classes']

        model = self.model
        image_encoder = model.image_encoder
        text_encoder = model.text_encoder
        prompt_learner = model.prompt_learner
        dtype = model.dtype

        s_im = self._task_augment(s_im)

        s_img_feat = image_encoder(s_im.type(dtype))
        s_img_feat = s_img_feat / s_img_feat.norm(dim=-1, keepdim=True)

        q_img_feat = image_encoder(q_im.type(dtype))
        q_img_feat = q_img_feat / q_img_feat.norm(dim=-1, keepdim=True)

        prompts = prompt_learner()
        tokenized_prompts = model.tokenized_prompts
        text_feat = text_encoder(prompts, tokenized_prompts)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

        if model.use_prototype:
            proto_feats = prompt_learner.get_prototypes()
            gate = torch.sigmoid(prompt_learner.proto_weight)
            text_feat = text_feat + gate * proto_feats
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

        ep_text_feat = text_feat[ep_classes]

        s_lb = episode['s_labels']
        support_protos = []
        for i, c in enumerate(ep_classes):
            mask = (s_lb == i)
            sp = s_img_feat[mask].mean(dim=0)
            sp = sp / sp.norm(dim=-1, keepdim=True)
            support_protos.append(sp)
        support_protos = torch.stack(support_protos)

        logit_scale = model.logit_scale.exp()
        logits = logit_scale * q_img_feat @ (support_protos + ep_text_feat).t() / 2.0
        logits = logit_scale * q_img_feat @ ep_text_feat.t()

        ce_loss = F.cross_entropy(logits, q_lb)

        proto_reg = torch.tensor(0.0, device=self.device)
        reg_lambda = getattr(mp, 'REG_LAMBDA', 0.01)
        if reg_lambda > 0 and model.use_prototype:
            prototypes = prompt_learner.get_prototypes(ep_classes)
            proto_reg = F.mse_loss(ep_text_feat, prototypes)

        loss = ce_loss + reg_lambda * proto_reg
        self.model_backward_and_update(loss)

        acc = (logits.argmax(1) == q_lb).float().mean().item()
        return {"loss": loss.item(), "acc": acc, "proto_reg": proto_reg.item()}

    def run_epoch(self):
        if not self.use_episodic:
            return super().run_epoch()
        self.set_model_mode("train")
        total_loss = 0.0
        total_acc = 0.0

        num_batches = getattr(self.mp_cfg, 'EPISODES_PER_EPOCH', 100)
        all_images, all_labels = self._load_support_images()

        for self.batch_idx in range(num_batches):
            episode = self._sample_episode(all_images, all_labels)
            loss_summary = self.forward_backward_episode(episode)

            total_loss += loss_summary["loss"]
            total_acc += loss_summary["acc"]

            if (self.batch_idx + 1) == num_batches:
                self.update_lr()

        avg_loss = total_loss / max(num_batches, 1)
        avg_acc = total_acc / max(num_batches, 1)

        if hasattr(self, '_writer') and self._writer and hasattr(self, 'epoch'):
            self._writer.add_scalar("train/loss", avg_loss, self.epoch)
            self._writer.add_scalar("train/acc", avg_acc, self.epoch)

        return {"loss": avg_loss, "acc": avg_acc}

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        prec = self.cfg.TRAINER.COOP.PREC
        if prec == "amp":
            with autocast():
                output = self.model(image)
                loss = F.cross_entropy(output, label)
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output = self.model(image)
            loss = F.cross_entropy(output, label)
            self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def before_epoch(self):
        if self.use_episodic:
            self._support_cache = None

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
            epoch = checkpoint["epoch"]

            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]
            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]
            if "prototypes" in state_dict:
                del state_dict["prototypes"]
            if "proto_weight" in state_dict:
                del state_dict["proto_weight"]

            print("Loading weights to {} from \"{}\" (epoch = {})".format(name, model_path, epoch))
            self._models[name].load_state_dict(state_dict, strict=False)
