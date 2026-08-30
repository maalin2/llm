import torch
from torch import nn

from .block import DecoderBlock


class TinyTransformerLM(nn.Module):
    """Tiny decoder-only transformer language model.

    Args:
        vocab_size: Size of the vocabulary.
        d_model: Embedding and hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of decoder blocks.
        d_ff: Feed-forward hidden dimension (typically 4 * d_model).
        max_seq_len: Maximum sequence length for positional embeddings.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional embedding
        self.positional_embedding = nn.Embedding(max_seq_len, d_model)

        # Stack of decoder blocks
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )

        # Final layer norm
        self.ln_final = nn.LayerNorm(d_model)

        # Linear head to vocab size
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        causal: bool = True,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Token indices of shape (batch_size, seq_len).
            causal: Whether to use causal masking in attention.
            attn_mask: Optional additive attention mask.

        Returns:
            Logits of shape (batch_size, seq_len, vocab_size).
        """
        batch_size, seq_len = input_ids.shape

        # Token embeddings
        x = self.token_embedding(input_ids)  # (B, T, d_model)

        # Add positional embeddings
        pos_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        pos_ids = pos_ids.unsqueeze(0).expand(batch_size, -1)  # (B, T)
        pos_embed = self.positional_embedding(pos_ids)  # (B, T, d_model)
        x = x + pos_embed

        # Pass through decoder blocks
        for block in self.blocks:
            x = block(x, causal=causal, attn_mask=attn_mask)

        # Final layer norm
        x = self.ln_final(x)

        # LM head
        logits = self.lm_head(x)  # (B, T, vocab_size)

        return logits


if __name__ == "__main__":
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]

    # Tiny config
    vocab_size = 100
    d_model = 32
    n_heads = 4
    n_layers = 2
    d_ff = 4 * d_model  # typical: 4 * d_model

    model = TinyTransformerLM(vocab_size, d_model, n_heads, n_layers, d_ff)

    # Random input: (B=2, T=8)
    batch_size, seq_len = 2, 8
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    # Forward pass
    logits = model(input_ids)

    # Check shape
    print("logits shape:", logits.shape)
    assert logits.shape == (batch_size, seq_len, vocab_size), (
        f"shape mismatch: {logits.shape} != {(batch_size, seq_len, vocab_size)}"
    )

    # Softmax the last position and print top-5 tokens
    last_logits = logits[:, -1, :]  # (B, vocab_size)
    probs = torch.softmax(last_logits, dim=-1)  # (B, vocab_size)

    for batch_idx in range(batch_size):
        top_5_probs, top_5_ids = torch.topk(probs[batch_idx], 5)
        print(f"\nBatch {batch_idx} - top-5 tokens (last position):")
        for prob, token_id in zip(top_5_probs, top_5_ids):
            print(f"  token_id={token_id.item()}, prob={prob.item():.4f}")

    print("\ncheckpoint 3 OK")
