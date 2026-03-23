import torch

from vlma.attacks.cross_modal import CrossModalObjective


def test_cross_loss_scalar_output() -> None:
    objective = CrossModalObjective()
    image_emb = torch.randn(4, 128)
    text_emb = torch.randn(4, 128)
    loss = objective.cross_loss(image_emb, text_emb)
    assert loss.dim() == 0
