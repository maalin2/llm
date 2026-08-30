"""Monkey-patch our DecoderBlock into HuggingFace's GPT2Model.

This module provides PatchedGPT2Block (a wrapper that adapts our custom DecoderBlock
to the GPT2Block signature) and patch_model() to swap out HF's blocks with ours.
"""

from typing import Any

import torch
from torch import nn

from src.transformer.block import DecoderBlock


class PatchedGPT2Block(nn.Module):
    """Wrapper around our DecoderBlock that matches GPT2Block's forward signature.

    GPT2Block.forward(
        hidden_states,
        past_key_values=None,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        use_cache=False,
        **kwargs
    ) -> Tensor

    We ignore cache/cross-attn args and pass hidden_states + attention_mask to our
    wrapped DecoderBlock. The additive attention_mask from GPT2Model is compatible
    with our scaled_dot_product_attention (it's added directly to scores).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.decoder_block = DecoderBlock(d_model, n_heads, d_ff)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            hidden_states: (batch_size, seq_len, d_model)
            past_key_values: Ignored (we don't support KV cache).
            attention_mask: Additive mask for attention scores (if provided).
            encoder_hidden_states: Ignored (no cross-attention).
            encoder_attention_mask: Ignored (no cross-attention).
            use_cache: Ignored (we don't support KV cache).
            **kwargs: Extra args ignored.

        Returns:
            Tensor of shape (batch_size, seq_len, d_model).
        """
        # Our DecoderBlock expects:
        #   - x: input tensor
        #   - causal: whether to use causal masking (GPT2 always does)
        #   - attn_mask: optional additive mask (from GPT2Model)
        x = self.decoder_block(hidden_states, causal=True, attn_mask=attention_mask)
        return x


def patch_model(model: Any) -> None:
    """Replace GPT2's blocks with our custom DecoderBlocks.

    Reads model.config to get d_model (n_embd), n_heads (n_head), n_layers (n_layer).
    Builds fresh PatchedGPT2Blocks, sets use_cache=False, and swaps model.transformer.h.

    Args:
        model: A transformers GPT2LMHeadModel loaded via AutoModelForCausalLM.
    """
    config = model.config

    # Extract config values.
    d_model = config.n_embd  # hidden size
    n_heads = config.n_head
    n_layers = config.n_layer
    # Compute d_ff as 4 * d_model (typical for transformers).
    d_ff = 4 * d_model

    # Disable KV cache (we do full recompute on each generate() call).
    model.config.use_cache = False

    # Build fresh PatchedGPT2Blocks.
    patched_blocks = nn.ModuleList(
        [PatchedGPT2Block(d_model, n_heads, d_ff) for _ in range(n_layers)]
    )

    # Swap the blocks.
    model.transformer.h = patched_blocks
