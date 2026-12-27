"""Listwise rerankers (73,729-param MLP and permutation-equivariant SetAttention) and loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_ARCHITECTURES: tuple[str, ...] = ("mlp", "set_transformer")


class ListwiseSetReranker(nn.Module):
    """3-layer MLP: 25 -> 256 (LN+ReLU+Drop) -> 256 (LN+ReLU+Drop) -> 1 (73,729 params)."""

    def __init__(
        self,
        input_dim: int = 25,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SetAttentionReranker(nn.Module):
    """2-layer Pre-LN permutation-equivariant cross-candidate Transformer reranker."""

    def __init__(
        self,
        input_dim: int = 25,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.dim_feedforward = int(dim_feedforward)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        self.in_proj = nn.Linear(self.input_dim, self.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_batch = x.dim() == 2
        if squeeze_batch:
            x = x.unsqueeze(0)
        h = self.in_proj(x)
        h = self.encoder(h)
        logits = self.head(self.out_norm(h)).squeeze(-1)
        return logits.squeeze(0) if squeeze_batch else logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_reranker(
    arch: str = "mlp",
    input_dim: int = 25,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    d_model: int = 128,
    nhead: int = 4,
    dim_feedforward: int = 256,
    num_layers: int = 2,
) -> nn.Module:
    if arch == "mlp":
        return ListwiseSetReranker(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    if arch == "set_transformer":
        return SetAttentionReranker(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported arch={arch!r}. Expected one of {VALID_ARCHITECTURES}.")


class ListNetLoss(nn.Module):
    """Cross-entropy between L1-normalized non-negative gains and model softmax logits.

    Uses p_i = y_i / sum_j y_j rather than softmax(y) so zero-gain redundant
    candidates receive exact zero target probability instead of exp(0) mass.
    Steps where sum_j y_j <= eps are skipped (returns None).
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor | None:
        if logits.numel() == 0:
            return None
        target_sum = targets.sum()
        # skip steps where no remaining candidate adds positive gain
        if float(target_sum.item()) <= self.eps:
            return None
        probs = targets / target_sum
        return -(probs * F.log_softmax(logits, dim=-1)).sum()
