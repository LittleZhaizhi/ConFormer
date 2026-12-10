"""Tokyo reconstruction of the paper's time-resolved condition branch."""

import torch
from torch import nn
from torch.nn import functional as F

from model.ConFormer import SelfAttentionLayer


class PaperConFormer(nn.Module):
    """Use one fixed road graph and a separate condition for each history step."""

    def __init__(
        self, *, support, graph_order, num_nodes, in_steps, out_steps, steps_per_day,
        input_dim, output_dim, input_embedding_dim, acc_embedding_dim,
        reg_embedding_dim, dow_embedding_dim, tod_embedding_dim, node_embedding_dim,
        num_heads, num_layers, dropout, adp_dropout, dow_dropout, tod_dropout,
        feed_forward_dim=256, variant="full",
    ):
        super().__init__()
        self.variant = variant
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.steps_per_day = steps_per_day
        self.graph_order = graph_order
        self.adp_dropout = adp_dropout
        self.dow_dropout = dow_dropout
        self.tod_dropout = tod_dropout
        self.register_buffer("support", support, persistent=False)

        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        self.acc_embedding = nn.Embedding(2, acc_embedding_dim)
        self.reg_embedding = nn.Embedding(2, reg_embedding_dim)
        self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim)
        self.node_embedding = nn.Parameter(torch.empty(in_steps, num_nodes, node_embedding_dim))
        nn.init.xavier_uniform_(self.node_embedding)

        width = (
            input_embedding_dim + acc_embedding_dim + reg_embedding_dim
            + dow_embedding_dim + tod_embedding_dim + node_embedding_dim
        )
        self.fusion = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.layers = nn.ModuleList(
            SelfAttentionLayer(width, width * (graph_order + 1), feed_forward_dim, num_heads, dropout, variant=variant)
            for _ in range(num_layers)
        )
        self.output_proj = nn.Linear(in_steps * width, out_steps * output_dim)

    def embed_history(self, x):
        """Embed Eq. (1) inputs in paper order at each history position."""
        if self.variant in ("no-accident", "no-regulation"):
            x = x.clone()
            x[..., 3 if self.variant == "no-accident" else 4] = 0
        accident = self.acc_embedding(x[..., 3].ne(0).long())
        regulation = self.reg_embedding(x[..., 4].ne(0).long())
        weekday = self.dow_embedding(x[..., 2].long())
        time_of_day = self.tod_embedding((x[..., 1] * self.steps_per_day).long())
        node = F.dropout(self.node_embedding.expand(x.shape[0], -1, -1, -1),
                         self.adp_dropout, training=self.training)
        return (
            self.input_proj(x[..., :self.input_dim]),
            accident,
            regulation,
            F.dropout(weekday, self.dow_dropout, training=self.training),
            F.dropout(time_of_day, self.tod_dropout, training=self.training),
            node,
        )

    def condition(self, features):
        """Concatenate zero-hop through K-hop features along the feature dimension."""
        hops = [features]
        for _ in range(self.graph_order):
            hops.append(torch.einsum("btvc,vw->btwc", hops[-1], self.support))
        return torch.cat(hops, dim=-1)

    def forward(self, x):
        features = self.fusion(torch.cat(self.embed_history(x), dim=-1))
        condition = self.condition(features)
        for layer in self.layers:
            features = layer(features, condition)

        batch, _, nodes, _ = features.shape
        output = self.output_proj(features.transpose(1, 2).flatten(2))
        return output.reshape(batch, nodes, self.out_steps, self.output_dim).transpose(1, 2)
