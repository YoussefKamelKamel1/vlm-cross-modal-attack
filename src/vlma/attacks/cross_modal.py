from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class CrossModalAttackConfig:
    epsilon: float = 8.0 / 255.0
    step_size: float = 2.0 / 255.0
    steps: int = 10
    lambda_task: float = 1.0
    targeted: bool = True


class CrossModalObjective:
    """Joint objective over embedding-space misalignment and task loss."""

    def __init__(self, lambda_task: float = 1.0):
        self.lambda_task = lambda_task

    @staticmethod
    def cross_loss(image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        image_embeddings = F.normalize(image_embeddings, dim=-1)
        text_embeddings = F.normalize(text_embeddings, dim=-1)
        cosine_sim = torch.sum(image_embeddings * text_embeddings, dim=-1)
        return (1.0 - cosine_sim).mean()

    def total_loss(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        logits: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> torch.Tensor:
        l_cross = self.cross_loss(image_embeddings, text_embeddings)
        l_task = F.cross_entropy(logits, target_labels)
        return l_cross + self.lambda_task * l_task


def projected_gradient_step(
    x: torch.Tensor,
    delta: torch.Tensor,
    grad: torch.Tensor,
    epsilon: float,
    step_size: float,
) -> torch.Tensor:
    """Single Linf projected update used by iterative attacks."""
    delta = delta + step_size * grad.sign()
    delta = torch.clamp(delta, -epsilon, epsilon)
    adv = torch.clamp(x + delta, 0.0, 1.0)
    return adv - x
