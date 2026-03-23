from dataclasses import dataclass


@dataclass
class PlaceholderVLM:
    name: str

    def __call__(self, image, text):
        raise NotImplementedError("Connect model-specific forward pass here.")


def load_placeholder_vlm(model_name: str) -> PlaceholderVLM:
    """Placeholder loader to keep the scaffold model-agnostic."""
    return PlaceholderVLM(name=model_name)
