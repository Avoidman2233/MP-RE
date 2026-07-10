"""Module E: MP-RE loss functions (pure functions, no state).

Extracted verbatim from ATPrompt/trainers/coop_mp_re.py:334-405.
No modifications — pure copy of the working code.

Public API:
    info_nce_loss(text_proto, visual_proto, temperature) -> scalar Tensor
    aspect_diversity_loss(aspects, div_type, div_temp) -> scalar Tensor
"""

import torch
from torch.nn import functional as F


def info_nce_loss(text_proto, visual_proto, temperature=0.07):
    """Symmetric InfoNCE: aligns text prototypes with visual prototypes.

    Args:
        text_proto: (n, dim) — L2-normalized text prototypes
        visual_proto: (n, dim) — L2-normalized visual prototypes
        temperature: softmax temperature (default 0.07)

    Returns:
        scalar loss = (CE(text→visual) + CE(visual→text)) / 2
    """
    visual_proto = visual_proto.to(text_proto.dtype)
    n = text_proto.shape[0]
    labels = torch.arange(n, device=text_proto.device)
    logits = text_proto @ visual_proto.t() / temperature
    loss_t2v = F.cross_entropy(logits, labels)
    loss_v2t = F.cross_entropy(logits.t(), labels)
    return (loss_t2v + loss_v2t) / 2


def aspect_diversity_loss(aspects, div_type='abs_cos', div_temp=0.1):
    """Encourage aspect prototypes to be dissimilar.

    Supports 6 diversity formulations:

    - 'abs_cos':      mean absolute cosine similarity (default/original)
    - 'sq_cos':       mean squared cosine (penalizes high sim harder)
    - 'proto_lvl':    operate on raw description level (N_PROTO × N_PROTO)
    - 'von_neumann':  spectral entropy (maximize effective rank)
    - 'max_suppress': penalize only the most similar pair
    - 'contrastive':  InfoNCE-style push between aspects

    Args:
        aspects: (n_cls, n_aspects, dim) — L2-normalized aspect features
        div_type: one of the 6 formulations above
        div_temp: temperature for 'contrastive' mode

    Returns:
        scalar diversity loss
    """
    n_cls, n_asp, dim = aspects.shape

    if div_type == 'abs_cos':
        sim = aspects @ aspects.transpose(-1, -2)
        mask = 1 - torch.eye(n_asp, device=aspects.device).unsqueeze(0)
        return (sim * mask).abs().mean()

    elif div_type == 'sq_cos':
        sim = aspects @ aspects.transpose(-1, -2)
        mask = 1 - torch.eye(n_asp, device=aspects.device).unsqueeze(0)
        return (sim * mask).pow(2).mean()

    elif div_type == 'proto_lvl':
        # This variant requires desc_features — caller must pass those as 'aspects'
        # When called from proto_lvl context, aspects is actually desc_features (n_cls, N_PROTO, dim)
        n_proto = aspects.shape[1]
        sim = aspects @ aspects.transpose(-1, -2)
        mask = 1 - torch.eye(n_proto, device=aspects.device).unsqueeze(0)
        return (sim * mask).abs().mean()

    elif div_type == 'von_neumann':
        n_cls_actual = aspects.shape[0]
        gram = aspects @ aspects.transpose(-1, -2)  # (n_cls, N, N)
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
        aspects_n = F.normalize(aspects, dim=-1)  # (n_cls, n_asp, dim)
        loss = 0.0
        for c in range(n_cls):
            logits = aspects_n[c] @ aspects_n[c].t() / div_temp  # (n_asp, n_asp)
            labels = torch.arange(n_asp, device=aspects_n.device)
            loss += F.cross_entropy(logits, labels)
        return loss / n_cls

    else:
        raise ValueError(f"Unknown div_type: {div_type}")
