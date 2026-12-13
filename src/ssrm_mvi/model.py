"""Static branch, directed temporal-change branch, and binary classifier."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn


MARS_STAGES = [0, 1, 2, 3, 4]

STAGE_SLICES: Dict[int, Tuple[int, int]] = {
    0: (0, 48),
    1: (48, 144),
    2: (144, 336),
    3: (336, 720),
    4: (720, 1488),
}

SEQUENCES = ["ap", "pvp", "tp", "hbp", "t1", "t2"]

DYNAMIC_SEQUENCES = ["t1", "ap", "pvp", "tp", "hbp"]

DYNAMIC_RELATIONS: List[Tuple[str, str, str]] = [
    ("t1", "ap", "both"),
    ("t1", "pvp", "baseline"),
    ("t1", "tp", "baseline"),
    ("t1", "hbp", "baseline"),
    ("ap", "pvp", "sequential"),
    ("pvp", "tp", "sequential"),
    ("tp", "hbp", "sequential"),
]

DYNAMIC_INDEX = {seq: i for i, seq in enumerate(DYNAMIC_SEQUENCES)}

RELATION_PAIR_INDICES = [(DYNAMIC_INDEX[a], DYNAMIC_INDEX[b]) for a, b, _ in DYNAMIC_RELATIONS]

MIL_OUT_DIM = 512

DYNAMIC_DIM = 512

NORM_TYPE = "batchnorm"

def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    w = mask.float().unsqueeze(-1)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

def masked_softmax(score: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    mask = mask.bool()
    score = score.masked_fill(~mask, -1e4)
    attn = torch.softmax(score, dim=dim) * mask.float()
    return attn / attn.sum(dim=dim, keepdim=True).clamp(min=1e-6)

class MeanAttentionPool(nn.Module):
    def __init__(self, token_dim: int, dropout: float = 0.1):
        super().__init__()
        hidden_dim = max(token_dim // 2, 64)
        self.score = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(token_dim * 2),
            nn.Linear(token_dim * 2, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        score = self.score(x).squeeze(-1)
        attn = masked_softmax(score, mask, dim=1)
        attn_pool = (attn.unsqueeze(-1) * x).sum(dim=1)
        mean_pool = masked_mean(x, mask)
        pooled = self.fuse(torch.cat([attn_pool, mean_pool], dim=-1))
        return pooled, attn

def make_norm(num_features: int) -> nn.Module:
    if NORM_TYPE == "batchnorm":
        return nn.BatchNorm1d(num_features)
    if NORM_TYPE == "layernorm":
        return nn.LayerNorm(num_features)
    raise ValueError(f"Unsupported NORM_TYPE={NORM_TYPE!r}")

class StaticBranch(nn.Module):
    def __init__(self, mars_in_dim: int, token_dim: int = MIL_OUT_DIM, dropout: float = 0.3):
        super().__init__()
        self.seq_projectors = nn.ModuleDict(
            {
                seq: nn.Sequential(
                    nn.Linear(mars_in_dim, token_dim),
                    nn.LayerNorm(token_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for seq in SEQUENCES
            }
        )
        self.pool = MeanAttentionPool(token_dim, dropout=0.1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        static_tokens = []
        for seq in SEQUENCES:
            feat_3d = batch[f"{seq}_local_feat"][:, 0, :]
            static_tokens.append(self.seq_projectors[seq](feat_3d))
        tokens = torch.stack(static_tokens, dim=1)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        pooled, attn = self.pool(tokens, mask)
        return {"tokens": tokens, "pooled": pooled, "attention": attn}

class SharedDynamicProjector(nn.Module):
    def __init__(self, mars_in_dim: int, dynamic_dim: int = DYNAMIC_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(mars_in_dim),
            nn.Linear(mars_in_dim, dynamic_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        phase_tokens = []
        for seq in DYNAMIC_SEQUENCES:
            feat = batch[f"{seq}_local_feat"][:, 0, :]
            phase_tokens.append(self.net(feat))
        return torch.stack(phase_tokens, dim=1)

class ExplicitChangeRelationEncoder(nn.Module):
    """Build seven directed enhancement-change tokens.

    Each relation uses ONLY:
        [target - source, source * target]

    Raw source/target states are intentionally excluded so that this branch
    is constrained to model inter-phase change rather than duplicate the
    static branch's phase-state representation.
    """

    def __init__(self, dynamic_dim: int = DYNAMIC_DIM, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dynamic_dim * 2),
            nn.Linear(dynamic_dim * 2, dynamic_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dynamic_dim * 2, dynamic_dim),
            nn.LayerNorm(dynamic_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, phase_tokens: torch.Tensor) -> torch.Tensor:
        rel_inputs = []
        for i, j in RELATION_PAIR_INDICES:
            source = phase_tokens[:, i, :]
            target = phase_tokens[:, j, :]
            directed_change = target - source
            interaction = source * target
            rel_inputs.append(torch.cat([directed_change, interaction], dim=-1))
        return self.net(torch.stack(rel_inputs, dim=1))

class ChangeIdentityPoolingBranch(nn.Module):
    """Explicit change tokens + learnable relation identity + attention pooling."""

    def __init__(self, mars_in_dim: int, dynamic_dim: int = DYNAMIC_DIM, dropout: float = 0.1):
        super().__init__()
        self.projector = SharedDynamicProjector(mars_in_dim, dynamic_dim)
        self.change_encoder = ExplicitChangeRelationEncoder(dynamic_dim, dropout=dropout)
        self.relation_identity = nn.Parameter(torch.zeros(1, len(DYNAMIC_RELATIONS), dynamic_dim))
        self.pool = MeanAttentionPool(dynamic_dim, dropout=dropout)
        nn.init.trunc_normal_(self.relation_identity, std=0.02)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        phase_tokens = self.projector(batch)
        change_tokens = self.change_encoder(phase_tokens)
        identified_tokens = change_tokens + self.relation_identity
        mask = torch.ones(identified_tokens.shape[:2], dtype=torch.bool, device=identified_tokens.device)
        pooled, attention = self.pool(identified_tokens, mask)
        return {
            "pooled": pooled,
            "phase_tokens": phase_tokens,
            "change_tokens": change_tokens,
            "temporal_tokens": identified_tokens,
            "temporal_attention": attention,
        }

class MARS_Static_TemporalAblation(nn.Module):
    """Static phenotype fused with the selected ChangeIdentityPool branch."""

    def __init__(self, mars_in_dim: int):
        super().__init__()
        self.branch_name = "change_identity_pool"
        self.static = StaticBranch(mars_in_dim)
        self.dynamic = ChangeIdentityPoolingBranch(mars_in_dim)

        self.classifier = nn.Sequential(
            nn.Linear(MIL_OUT_DIM + DYNAMIC_DIM, 256),
            make_norm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            make_norm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor], return_intermediates: bool = False) -> Dict[str, torch.Tensor]:
        static = self.static(batch)
        dynamic = self.dynamic(batch)
        fused = torch.cat([static["pooled"], dynamic["pooled"]], dim=-1)
        logits = self.classifier(fused)
        out = {"logits": logits, "prob": torch.sigmoid(logits)}
        if return_intermediates:
            out["static_tokens"] = static["tokens"]
            out["static_attention"] = static["attention"]
            out["dynamic_feat"] = dynamic["pooled"]
            for key, value in dynamic.items():
                if key != "pooled":
                    out[f"dynamic_{key}"] = value
        return out

def build_model(mars_in_dim: int) -> nn.Module:
    return MARS_Static_TemporalAblation(mars_in_dim=mars_in_dim)
