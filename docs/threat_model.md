# Threat Model

## Adversary Goal
Cause a VLM to output a targeted unsafe or incorrect semantic interpretation.

## Adversary Capability
- White-box for open models (CLIP, LLaVA, BLIP-2)
- Query-limited black-box transfer for closed models (e.g., GPT-4V)
- L_inf-bounded perturbation budget

## Access Assumptions
- Image input can be modified
- Prompt may be fixed or selected from a known query set
- Model weights available only in white-box setting

## Evaluation Protocol
Report ASR at multiple epsilon values and across prompts to capture prompt-conditioned vulnerability.
