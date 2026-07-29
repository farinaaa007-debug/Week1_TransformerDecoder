import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding

    Adds positional information to token embeddings so that
    the Transformer can understand the order of words in a sequence.

    Reference:
    "Attention Is All You Need" (Vaswani et al., 2017)
    """

    def __init__(
        self,
        d_model,
        max_length=5000,
        dropout=0.1
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_length, d_model)

        position = torch.arange(
            0,
            max_length,
            dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            ).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        # Save as non-trainable tensor
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x shape:
        (batch_size, sequence_length, d_model)
        """

        sequence_length = x.size(1)

        x = x + self.pe[:, :sequence_length]

        return self.dropout(x)