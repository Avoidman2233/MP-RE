"""Black-box test for Module B: text_encoder.py

Tests TextEncoder — constructs random inputs, verifies output shape and no NaN.
No GPU required.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from mpre.models.text_encoder import TextEncoder


class MockCLIPModel:
    """Minimal mock of CLIP model attributes needed by TextEncoder."""
    def __init__(self, dim=512, vocab_size=49408, max_len=77):
        self.dtype = torch.float32
        # Mock transformer as a simple Linear layer
        self.transformer = torch.nn.Sequential(
            torch.nn.Linear(dim, dim),
            torch.nn.LayerNorm(dim),
        )
        self.positional_embedding = torch.nn.Parameter(torch.randn(max_len, dim))
        self.ln_final = torch.nn.LayerNorm(dim)
        self.text_projection = torch.nn.Parameter(torch.randn(dim, dim))


def test_text_encoder_shape():
    """Test: forward pass produces correct output shape."""
    dim = 512
    batch_size = 8
    n_tokens = 77

    mock_clip = MockCLIPModel(dim=dim)
    encoder = TextEncoder(mock_clip)
    encoder.eval()

    prompts = torch.randn(batch_size, n_tokens, dim)
    tokenized = torch.randint(0, 49408, (batch_size, n_tokens))

    with torch.no_grad():
        output = encoder(prompts, tokenized)

    assert output.shape == (batch_size, dim), \
        f"Expected shape {(batch_size, dim)}, got {output.shape}"
    assert not torch.isnan(output).any(), "Output contains NaN"
    print(f"[PASS] test_text_encoder_shape — output shape: {output.shape}")


def test_text_encoder_no_nan():
    """Test: edge case inputs don't produce NaN."""
    dim = 512
    batch_size = 4
    n_tokens = 77

    mock_clip = MockCLIPModel(dim=dim)
    encoder = TextEncoder(mock_clip)
    encoder.eval()

    # Zero input
    prompts = torch.zeros(batch_size, n_tokens, dim)
    tokenized = torch.zeros(batch_size, n_tokens, dtype=torch.long)

    with torch.no_grad():
        output = encoder(prompts, tokenized)

    assert not torch.isnan(output).any(), "Zero input caused NaN"
    print("[PASS] test_text_encoder_no_nan")


if __name__ == '__main__':
    test_text_encoder_shape()
    test_text_encoder_no_nan()
