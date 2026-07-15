"""Module F: MPREModule — the core MP-RE prototype enhancement.

Extracted from ATPrompt/trainers/coop_mp_re.py ProtoPromptLearner_RE (lines 144-256).
Decoupled from CoOp prompt construction — only handles prototype logic.

Public API:
    MPREModule(cfg, classnames, clip_model)
        .enhance_text_features(text_features, indices=None) -> enhanced
        .get_text_prototypes(indices=None) -> prototypes
        .get_aspect_prototypes(indices=None) -> aspects
        .compute_visual_prototype(image_features, labels) -> visual_protos
        .compute_extra_losses(text_features, image_features, labels) -> dict

Constructor injection pattern:
    model = CustomCLIP(..., mpre=MPREModule(...))
    # In forward():
    if self.mpre is not None:
        text_features = self.mpre.enhance_text_features(text_features)
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

from mpre.models.cross_attention import CrossAttentionAggregator
from mpre.models.description_loader import load_gpt_descriptions
from mpre.enhancement.losses import info_nce_loss, aspect_diversity_loss


class MPREModule(nn.Module):
    """MP-RE prototype enhancement module.

    Pure nn.Module — no training loop coupling, no global state.
    Constructor-injected into any method's CustomCLIP.

    Learnable parameters:
        proto_gate: (n_cls, 1) — per-class sigmoid gate
        visual_proj: Linear(dim, dim) — visual prototype projector
        visual_aspect_queries: (n_aspects, dim) — for visual prototype decomposition
        alpha_tv: scalar — text-visual fusion weight
    """

    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        mp = cfg.TRAINER.MP_RE
        self.dim = clip_model.ln_final.weight.shape[0]
        self.dtype = clip_model.dtype
        self.n_cls = len(classnames)
        self.n_aspects = mp.N_ASPECTS
        self.use_visual = getattr(mp, 'USE_VISUAL', True)
        self.use_aspect = self.n_aspects > 1
        self.gate_temperature = getattr(mp, 'GATE_TEMPERATURE', 1.0)
        self.infonce_temperature = getattr(mp, 'INFONCE_TEMP', 0.07)
        self.aspect_div_weight = getattr(mp, 'ASPECT_DIV_WEIGHT', 0.0)
        self.aspect_div_type = getattr(mp, 'ASPECT_DIV_TYPE', 'abs_cos')

        # ── GPT description features (buffers, not parameters) ──
        result = load_gpt_descriptions(cfg, classnames, clip_model, self.dim, self.dtype)
        if result is not None:
            self.register_buffer("desc_features", result[0])
            self.register_buffer("desc_mask", result[1])

        # ── Multi-aspect cross-attention aggregator ──
        if self.use_aspect:
            self.text_aspect_agg = CrossAttentionAggregator(self.dim, self.n_aspects)
            # Convert to target dtype at construction (avoids _ensure_dtype race)
            self.text_aspect_agg = self.text_aspect_agg.to(self.dtype)

        # ── Mean text prototype (fallback when n_aspects=1) ──
        if result is not None:
            mean_proto = result[0].sum(dim=1) / result[1].sum(dim=1, keepdim=True).clamp(min=1)
            mean_proto = mean_proto / mean_proto.norm(dim=-1, keepdim=True)
            self.register_buffer("text_prototype_mean", mean_proto)

        # ── Visual prototype queries ──
        if self.use_aspect:
            self.visual_aspect_queries = nn.Parameter(
                torch.randn(self.n_aspects, self.dim, dtype=self.dtype) * 0.02)

        # ── Visual projector ──
        self.visual_proj = nn.Linear(self.dim, self.dim).to(self.dtype)

        # ── Global learnable sigmoid gate (class-agnostic → generalizes) ──
        # A single scalar controlling prototype participation for ALL classes.
        # Trained on base, transfers perfectly to novel.
        self.proto_gate = nn.Parameter(torch.zeros(1, dtype=self.dtype))

        # ── Text-visual fusion weight ──
        self.alpha_tv = nn.Parameter(torch.tensor(0.5, dtype=self.dtype))

    # ═══════════════════════════════════════════════════════════════
    # Public API
    # ═══════════════════════════════════════════════════════════════

    def enhance_text_features(self, text_features, indices=None):
        """Core MP-RE operation: text_features += sigmoid(gate) * prototype → re-normalize.

        Args:
            text_features: (n_classes, dim) — L2-normalized text embeddings
            indices: optional tensor — subset of classes to enhance

        Returns:
            enhanced: (n_classes, dim) — L2-normalized
        """
        proto = self.get_text_prototypes(indices)
        gate = torch.sigmoid(self.proto_gate / self.gate_temperature)  # global scalar → broadcasts
        enhanced = text_features + gate * proto
        return enhanced / enhanced.norm(dim=-1, keepdim=True)

    def get_text_prototypes(self, indices=None):
        """Get text prototypes for all (or specified) classes.

        With multi-aspect: cross-attention → mean over aspects.
        Without: uses pre-computed mean prototype.
        If force_mean_proto=True: always uses mean (for unbiased novel eval).

        Args:
            indices: optional tensor — subset of class indices

        Returns:
            prototypes: (n_classes, dim) — L2-normalized
        """
        if self.use_aspect and not getattr(self, 'force_mean_proto', False):
            feats = self.desc_features
            if indices is not None:
                feats = feats[indices]
            aspects, _ = self.text_aspect_agg(feats)
            proto = aspects.mean(dim=1)
            proto = proto / proto.norm(dim=-1, keepdim=True)
            return proto
        else:
            proto = self.text_prototype_mean
            if indices is not None:
                proto = proto[indices]
            return proto

    def get_aspect_prototypes(self, indices=None):
        """Get per-aspect prototypes (for diversity loss).

        Args:
            indices: optional tensor — subset of class indices

        Returns:
            aspects: (n_classes, n_aspects, dim) — L2-normalized,
                     or (n_classes, 1, dim) if use_aspect=False
        """
        if not self.use_aspect:
            proto = self.get_text_prototypes(indices)
            return proto.unsqueeze(1)
        feats = self.desc_features
        if indices is not None:
            feats = feats[indices]
        aspects, _ = self.text_aspect_agg(feats)
        aspects = aspects / aspects.norm(dim=-1, keepdim=True)
        return aspects

    def compute_visual_prototype(self, image_features, labels):
        """Compute per-class visual prototypes from batch image features.

        Only computes prototypes for classes actually present in the batch
        (using labels.unique()). This prevents InfoNCE from pushing text
        prototypes toward zero vectors for missing classes.

        Args:
            image_features: (batch, dim) — L2-normalized image features
            labels: (batch,) — class labels

        Returns:
            visual_protos: (n_unique_classes, dim) — L2-normalized
        """
        unique_labels = labels.unique()
        visual_protos = []
        for lbl in unique_labels:
            mask = (labels == lbl)
            proto = image_features[mask].mean(dim=0)
            proto = proto / proto.norm(dim=-1, keepdim=True)
            visual_protos.append(proto)
        return torch.stack(visual_protos)

    def compute_extra_losses(self, image_features, labels):
        """Compute MP-RE auxiliary losses.

        Args:
            image_features: (batch, dim) — image features from the current batch
            labels: (batch,) — class labels

        Returns:
            dict with zero or more of: 'infonce', 'aspect_div'
        """
        losses = {}

        if not self.use_visual or image_features is None:
            return losses

        unique_labels = labels.unique()

        # ── InfoNCE: align text prototypes with visual prototypes ──
        visual_proto = self.compute_visual_prototype(image_features, labels)
        if visual_proto.shape[0] >= 2:
            text_proto = self.get_text_prototypes(unique_labels)
            losses['infonce'] = info_nce_loss(text_proto, visual_proto,
                                              temperature=self.infonce_temperature)

        # ── Aspect diversity: encourage diverse aspect decomposition ──
        div_weight = getattr(self, 'aspect_div_weight', 0.0)
        if div_weight > 0 and self.use_aspect and not getattr(self, 'force_mean_proto', False):
            aspects = self.get_aspect_prototypes(unique_labels)
            div_type = getattr(self, 'aspect_div_type', 'abs_cos')
            losses['aspect_div'] = aspect_diversity_loss(aspects, div_type=div_type)

        return losses
