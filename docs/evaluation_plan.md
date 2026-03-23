# Experimental Evaluation Plan

## Datasets
- MSCOCO
- VQAv2
- NoCaps
- ImageNet with text annotations

## Models
- CLIP (ViT-L/14)
- LLaVA-1.5
- BLIP-2
- Flamingo (if available)
- GPT-4V (black-box transfer only)

## Metrics
- Attack Success Rate (ASR)
- CLIP similarity drop
- CIDEr / BLEU degradation
- FID of perturbed images

## Baselines
- FGSM
- PGD (vision only)
- Text-only perturbation baseline

## Ablations
- lambda_task sweep
- epsilon sweep
- prompt-conditioned vs prompt-agnostic optimization
