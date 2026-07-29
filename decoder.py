import torch
import torch.nn as nn

from attention import MultiHeadAttention
from feedforward import FeedForward


class DecoderBlock(nn.Module):
    """
    Transformer Decoder Block

    Components:
    1. Multi-Head Self Attention
    2. Residual Connection
    3. Layer Normalization
    4. Feed Forward Network
    5. Dropout
    """

    def __init__(
        self,
        d_model,
        num_heads,
        hidden_dim,
        dropout=0.1
    ):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            embed_size=d_model,
            heads=num_heads
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model)

        self.feed_forward = FeedForward(
            embed_size=d_model,
            forward_expansion=hidden_dim // d_model,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        # -----------------------------
        # Multi-Head Self Attention
        # -----------------------------
        attention = self.self_attention(
            x,
            x,
            x,
            mask
        )

        # -----------------------------
        # Residual Connection + LayerNorm
        # -----------------------------
        x = self.norm1(
            x + self.dropout(attention)
        )

        # -----------------------------
        # Feed Forward Network
        # -----------------------------
        forward = self.feed_forward(x)

        # -----------------------------
        # Residual Connection + LayerNorm
        # -----------------------------
        out = self.norm2(
            x + self.dropout(forward)
        )

        return out