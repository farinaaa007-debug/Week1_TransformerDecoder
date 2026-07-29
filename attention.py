import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()

        assert embed_size % heads == 0, "Embedding size must be divisible by number of heads."

        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)

        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, values, keys, query, mask=None):

        N = query.shape[0]

        value_len = values.shape[1]
        key_len = keys.shape[1]
        query_len = query.shape[1]

        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(query)

        values = values.view(
            N,
            value_len,
            self.heads,
            self.head_dim
        )

        keys = keys.view(
            N,
            key_len,
            self.heads,
            self.head_dim
        )

        queries = queries.view(
            N,
            query_len,
            self.heads,
            self.head_dim
        )

        energy = torch.einsum(
            "nqhd,nkhd->nhqk",
            queries,
            keys
        )

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = torch.softmax(
            energy / math.sqrt(self.head_dim),
            dim=-1
        )

        out = torch.einsum(
            "nhqk,nkhd->nqhd",
            attention,
            values
        )

        out = out.reshape(
            N,
            query_len,
            self.embed_size
        )

        out = self.fc_out(out)

        return out