import torch
from torch import nn

from .attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.gelu(self.linear1(x)))


class DecoderBlock(nn.Module):
    """Decoder block with pre-norm residual connections.

    Pre-norm pattern:
    - x = x + attn(norm1(x))
    - x = x + ffn(norm2(x))
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(
        self, x: torch.Tensor, causal: bool = True, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal=causal, attn_mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


if __name__ == "__main__":
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]

    batch, seq_len, d_model, n_heads = 2, 6, 16, 4
    d_ff = 64  # typical: 4 * d_model

    block = DecoderBlock(d_model, n_heads, d_ff)

    x = torch.randn(batch, seq_len, d_model)
    out = block(x)

    print("output shape:", out.shape)
    assert out.shape == x.shape, f"shape mismatch: {out.shape} != {x.shape}"

    has_nans = torch.isnan(out).any().item()
    print("contains NaNs:", has_nans)
    assert not has_nans, "output contains NaNs"

    print("checkpoint 2 OK")
