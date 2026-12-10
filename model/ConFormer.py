import torch
from torch import nn
from timm.layers import DropPath
from timm.models.vision_transformer import Mlp

from model.tky_dual_axis import DualAxisAttention


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class SelfAttentionLayer(nn.Module):
    def __init__(
        self,
        model_dim,
        c_dim,
        feed_forward_dim=2048,
        num_heads=8,
        dropout=0,
    ):
        super().__init__()

        self.attn = DualAxisAttention(model_dim, c_dim, num_heads)
        self.ln1 = nn.LayerNorm(model_dim, elementwise_affine=False, eps=1e-6)
        self.ln2 = nn.LayerNorm(model_dim, elementwise_affine=False, eps=1e-6)
        self.feed_forward = Mlp(
            in_features=model_dim,
            hidden_features=feed_forward_dim,
            act_layer=nn.ReLU,
            drop=dropout,
        )
        self.dropout = DropPath(dropout)
        self.GLN = nn.Sequential(nn.ReLU(), nn.Linear(c_dim, 6 * model_dim, bias=True))

    def modulation_parameters(self, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.GLN(c).chunk(6, dim=-1)
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.modulation_parameters(c)
        normalized = modulate(self.ln1(x), shift_msa, scale_msa)
        attention = self.attn(normalized, c)
        x = x + self.dropout(gate_msa * attention)
        x = x + self.dropout(
            gate_mlp * self.feed_forward(modulate(self.ln2(x), shift_mlp, scale_mlp))
        )
        return x
