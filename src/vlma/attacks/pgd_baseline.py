from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PGDBaselineConfig:
    epsilon: float = 8.0 / 255.0
    step_size: float = 2.0 / 255.0
    steps: int = 10


def pgd_vision_only(
    model,
    x: torch.Tensor,
    target_labels: torch.Tensor,
    config: PGDBaselineConfig,
) -> torch.Tensor:
    """Baseline PGD that ignores language-side alignment."""
    delta = torch.zeros_like(x, requires_grad=True)

    for _ in range(config.steps):
        logits = model(x + delta)
        loss = F.cross_entropy(logits, target_labels)
        loss.backward()

        with torch.no_grad():
            delta += config.step_size * delta.grad.sign()
            delta.clamp_(-config.epsilon, config.epsilon)
            delta.copy_(torch.clamp(x + delta, 0.0, 1.0) - x)
            delta.grad.zero_()

    return (x + delta).detach()
