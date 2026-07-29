import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise Feed Forward Network used inside
    the Transformer Decoder Block.

    Architecture:
    Linear -> GELU -> Dropout -> Linear -> Dropout
    """

    def __init__(
        self,
        embed_size,
        forward_expansion=4,
        dropout=0.1
    ):
        super().__init__()

        hidden_size = embed_size * forward_expansion

        self.network = nn.Sequential(

            nn.Linear(embed_size, hidden_size),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_size, embed_size),

            nn.Dropout(dropout)

        )

        self._initialize_weights()

    def _initialize_weights(self):

        """
        Xavier Initialization
        """

        for module in self.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(module.weight)

                if module.bias is not None:

                    nn.init.zeros_(module.bias)

    def forward(self, x):

        return self.network(x)