# Problem Framing

Standard adversarial attacks focus on unimodal vision models, while VLMs require perturbations that break both visual classification and language-grounded interpretation.

## Hypothesis
A perturbation that shifts visual embeddings may fail unless it also shifts image-text alignment in the shared embedding space.

## Contribution Statement
We optimize a joint objective over:
1. Cross-modal embedding misalignment
2. Task-level adversarial output behavior

This targets the fusion behavior directly rather than one encoder in isolation.
