from ai_hw3.config import load_config


def test_experiment_config_names_selected_tasks():
    config = load_config("configs/experiments.yaml")

    assert config["breakout"]["env_id"] == "BreakoutNoFrameskip-v4"
    assert config["breakout"]["documented_env_id"] == "ALE/Breakout-v5"
    assert config["bipedal"]["env_id"] == "BipedalWalker-v3"
    assert set(config["bipedal"]["algorithms"]) == {"ppo", "sac"}
