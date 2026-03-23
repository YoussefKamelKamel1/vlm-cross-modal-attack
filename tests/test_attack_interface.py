from vlma.attacks.cross_modal import CrossModalAttackConfig


def test_default_attack_config_values() -> None:
    cfg = CrossModalAttackConfig()
    assert cfg.steps > 0
    assert cfg.epsilon > 0
