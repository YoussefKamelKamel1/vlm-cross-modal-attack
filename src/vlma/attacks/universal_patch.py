from dataclasses import dataclass

import torch


@dataclass
class UniversalPatchConfig:
    patch_size: int = 64
    epsilon: float = 8.0 / 255.0


def apply_patch(image: torch.Tensor, patch: torch.Tensor, top: int, left: int) -> torch.Tensor:
    """Paste a patch into a BCHW tensor image."""
    patched = image.clone()
    _, _, h, w = patched.shape
    ph, pw = patch.shape[-2:]

    top = min(max(top, 0), h - ph)
    left = min(max(left, 0), w - pw)
    patched[:, :, top : top + ph, left : left + pw] = patch
    return patched
