"""Module B: TextEncoder for CLIP.

Extracted verbatim from ATPrompt/trainers/coop_mp_re.py:44-60.
No modifications — pure copy of the working code.

Public API:
    TextEncoder(clip_model).forward(prompts, tokenized_prompts) -> text_features
"""

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """Extracts EOT token feature from CLIP text transformer output.

    Args:
        clip_model: CLIP model with .transformer, .positional_embedding,
                    .ln_final, .text_projection, .dtype

    Forward:
        prompts: (batch, n_tokens, dim) — prompt embeddings
        tokenized_prompts: (batch, n_tokens) — token IDs (long)
        Returns: text_features (batch, dim) — before L2 normalization
    """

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
