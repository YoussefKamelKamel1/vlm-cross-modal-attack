import argparse
from pathlib import Path

import yaml

from vlma.attacks.cross_modal import CrossModalAttackConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cross-modal adversarial attack experiment")
    parser.add_argument("--config", type=Path, required=True, help="Path to attack config YAML")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    config = CrossModalAttackConfig(**cfg)
    print("Loaded attack config:", config)
    print("TODO: Connect dataset/model pipelines and execute iterative optimization.")


if __name__ == "__main__":
    main()
