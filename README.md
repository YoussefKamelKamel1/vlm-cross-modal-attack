# Cross-Modal Adversarial Attacks for Vision-Language Models

Research codebase for studying attacks that jointly optimize visual perturbation and language alignment failures in VLMs.

## Core Idea
Unlike unimodal attacks, the perturbation is optimized against both embedding alignment and downstream task behavior:

\[
\max_{\delta} \; \mathcal{L}_{cross}(f_{vision}(x+\delta), f_{language}(t)) + \lambda\,\mathcal{L}_{task}(VLM(x+\delta, t), y_{target})
\]
subject to \(\|\delta\|_\infty \le \epsilon\).

## Attack Variants
- Targeted semantic swap
- Modal inconsistency injection
- Prompt-conditioned attack
- Universal cross-modal patch

## Structure
- `src/vlma/`: Core library code
- `configs/`: Attack and model configs
- `scripts/`: CLI entry scripts
- `docs/`: Threat model, evaluation plan, related work notes
- `tests/`: Unit tests and regression checks
- `data/`: Local dataset staging (not tracked)
- `outputs/`: Checkpoints, logs, and figures

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python scripts/run_attack.py --config configs/attack/targeted_swap.yaml
```

## Initial Scope
- Models: CLIP (ViT-L/14), LLaVA-1.5, BLIP-2
- Datasets: MSCOCO, VQAv2, NoCaps, ImageNet-text
- Metrics: ASR, CLIP similarity drop, CIDEr/BLEU delta, FID
- Baselines: FGSM, PGD (vision-only), TextFooler-style text-only

## GitHub Publishing
After local setup:
```powershell
git init
git add .
git commit -m "Initial scaffold: cross-modal VLM attack framework"
# Optional if GitHub CLI is authenticated
gh repo create vlm-cross-modal-attack --public --source . --remote origin --push
```
