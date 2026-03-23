from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttackMetrics:
    attack_success_rate: float
    clip_similarity_drop: float


def clip_similarity(image_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    i = F.normalize(image_emb, dim=-1)
    t = F.normalize(text_emb, dim=-1)
    return torch.sum(i * t, dim=-1)


def compute_attack_success(pred: torch.Tensor, target: torch.Tensor) -> float:
    return (pred == target).float().mean().item()
