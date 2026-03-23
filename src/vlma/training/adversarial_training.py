import torch


def consistency_regularizer(vision_emb: torch.Tensor, language_emb: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """Penalize large modal disagreement as a simple defense primitive."""
    cos = torch.nn.functional.cosine_similarity(vision_emb, language_emb, dim=-1)
    return torch.relu(margin - cos).mean()
