import math

import torch
from torch import nn


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """q, k, v: (..., seq_len, head_dim). attn_mask: additive mask broadcastable to scores."""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    if causal:
        seq_len_q, seq_len_k = q.size(-2), k.size(-2)
        causal_mask = torch.triu(
            torch.full((seq_len_q, seq_len_k), float("-inf"), device=q.device), diagonal=1
        )
        scores = scores + causal_mask

    if attn_mask is not None:
        scores = scores + attn_mask

    weights = torch.softmax(scores, dim=-1)
    return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.n_heads, self.head_dim)
        return x.transpose(1, 2)  # (batch, n_heads, seq_len, head_dim)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.n_heads * self.head_dim)

    def forward(
        self, x: torch.Tensor, causal: bool = True, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        attn_out = scaled_dot_product_attention(q, k, v, causal=causal, attn_mask=attn_mask)
        merged = self._merge_heads(attn_out)
        return self.out_proj(merged)


if __name__ == "__main__":
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType] -- torch's own stub for this is imperfect

    batch, seq_len, d_model, n_heads = 2, 6, 16, 4
    mha = MultiHeadAttention(d_model, n_heads)

    x = torch.randn(batch, seq_len, d_model)
    out = mha(x)
    print("output shape:", out.shape)
    assert out.shape == x.shape

    # causality check: changing the last token must not change earlier positions' outputs
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(batch, d_model)
    out2 = mha(x2)

    earlier_unchanged = torch.allclose(out[:, :-1, :], out2[:, :-1, :], atol=1e-6)
    print("earlier positions unaffected by future token change:", earlier_unchanged)
    assert earlier_unchanged, "causal mask leaked future information into earlier positions"

    print("checkpoint 1 OK")
