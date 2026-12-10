"""Adapt the accepted stage-zero backbone to Alameda without changing its blocks."""

import torch
from torch import nn
from torch.nn import functional as F

from model.tky_paper import PaperConFormer


BACKBONE_COMMIT = "28dd1700be0925da0297cf102fd3981c36d733f6"


class XTrafficConFormer(PaperConFormer):
    """Keep the full-03 graph/attention/GLN, replace only the dataset interfaces.

    A released Alameda window supplies one event/node assignment, not an event
    time series. The same assignment is broadcast over all historical steps.
    """

    def __init__(self, *, support, event_vocab_size, isolate_event_init=True, **kwargs):
        if kwargs["reg_embedding_dim"] != 0:
            raise ValueError("Alameda has no separate historical regulation channel")
        super().__init__(support=support, **kwargs)
        # The base is always constructed with its two-row table. A different
        # event vocabulary therefore cannot shift any shared initialization.
        if isolate_event_init:
            with torch.random.fork_rng(devices=[]):
                self.acc_embedding = nn.Embedding(event_vocab_size, kwargs["acc_embedding_dim"])
        else:
            self.acc_embedding = nn.Embedding(event_vocab_size, kwargs["acc_embedding_dim"])

    def embed_history(self, x):
        event = self.acc_embedding(x[..., 3].long())
        # The release stores normalized calendar grids. Round before lookup at
        # every historical step, avoiding float truncation to the preceding slot.
        tod = torch.round(x[..., 1] * self.steps_per_day).long()
        weekday = self.dow_embedding(x[..., 2].long())
        time_of_day = self.tod_embedding(tod)
        node = F.dropout(self.node_embedding.expand(x.shape[0], -1, -1, -1),
                         self.adp_dropout, training=self.training)
        # The disabled regulation table has zero width. Keep its empty state
        # for checkpoint compatibility, but never enter CUDA embedding backward.
        return (
            self.input_proj(x[..., :self.input_dim]), event,
            F.dropout(weekday, self.dow_dropout, training=self.training),
            F.dropout(time_of_day, self.tod_dropout, training=self.training), node,
        )

    def forward(self, x, *, event_ids):
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError("Expected Alameda history [batch,time,node,3]")
        if event_ids.shape != (x.shape[0], x.shape[2]) or event_ids.dtype != torch.long:
            raise ValueError("Expected integer event IDs [batch,node]")
        events = event_ids[:, None, :, None].expand(-1, x.shape[1], -1, -1)
        adapted = torch.cat((x, events.to(x.dtype), torch.zeros_like(events, dtype=x.dtype)), dim=-1)
        return super().forward(adapted)
