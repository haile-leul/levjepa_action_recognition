"""The SSv2 probe of the LeVJEPA paper (arXiv 2608.27395, Appendix C).

The paper uses the attentive probe of V-JEPA (Bardes et al. 2024) "without
modification". This is a copy of V-JEPA's AttentiveClassifier
(facebookresearch/jepa, src/models/attentive_pooler.py, depth=1):

    one learnable query  q                      (1, D)
    q = q + CrossAttention(q, LayerNorm(tokens))     16 heads, attends to every token
    q = q + MLP(LayerNorm(q))                    Linear D->4D, GELU, Linear 4D->D
    logits = Linear(q)                           D -> 174

The tokens are all the encoder's output tokens: one per frame and patch (tau = 1)
plus the [cls] token. They carry no absolute position: positions are rotary
embeddings inside the encoder.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)       # created but unused in V-JEPA's CrossAttention; kept for parity

    def forward(self, q, x):
        B, n, C = q.shape
        N, h = x.shape[1], self.num_heads
        q = self.q(q).reshape(B, n, h, C // h).transpose(1, 2)
        k, v = self.kv(x).reshape(B, N, 2, h, C // h).permute(2, 0, 3, 1, 4)
        q = F.scaled_dot_product_attention(q, k, v)
        return q.transpose(1, 2).reshape(B, n, C)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.fc1(self.dropout(x)))))


class PaperProbe(nn.Module):
    """Input: patch tokens (B, T, H, W, D) and optionally [cls] (B, D). Output: logits (B, num_classes)."""

    def __init__(self, embed_dim: int = 1024, num_heads: int = 16, mlp_ratio: float = 4.0,
                 num_classes: int = 174, init_std: float = 0.02, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.xattn = CrossAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout)
        self.dropout = nn.Dropout(dropout)      # not in V-JEPA: 0 = the paper's probe
        self.linear = nn.Linear(embed_dim, num_classes)

        # V-JEPA's initialisation: truncated normal 0.02, zero biases, then the
        # residual output layer divided by sqrt(2)
        nn.init.trunc_normal_(self.query, std=init_std)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=init_std)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.xattn.proj.weight.div_(math.sqrt(2.0))
            self.mlp.fc2.weight.div_(math.sqrt(2.0))

    def forward(self, patches, cls=None):
        x = patches.flatten(1, -2)                         # (B, T*H*W, D)
        if cls is not None:
            x = torch.cat([cls[:, None].to(x.dtype), x], 1)  # (B, 1 + T*H*W, D)
        q = self.query.expand(len(x), -1, -1)
        q = q + self.xattn(q, self.norm1(x))
        q = q + self.mlp(self.norm2(q))
        return self.linear(self.dropout(q[:, 0]))
