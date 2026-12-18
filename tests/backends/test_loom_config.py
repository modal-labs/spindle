import pytest

from spindle.configs.qwen35_4b_lora_32k_loom import Config as Qwen35Loom
from spindle.deployments import DeploymentConfig


def test_fsdp_is_opt_in_and_only_changes_the_trainer() -> None:
    default = DeploymentConfig.create(Qwen35Loom(loom_cfg={}))
    sharded = DeploymentConfig.create(Qwen35Loom())
    assert default.trainer_settings["loom"]["cp"] == 2
    assert default.trainer_settings["loom"]["fsdp"] == 1
    assert sharded.trainer_settings["loom"]["fsdp"] == 2
    assert sharded.trainer_revision() != default.trainer_revision()
    assert sharded.inference_identity() == default.inference_identity()


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"model": "example:custom_model"}, "Unsupported Loom checkpoint"),
        ({"weights_revision": "main"}, "weights_revision"),
        ({"trainer_nodes": 2}, "single-node"),
        ({"parameterization": "full"}, "lora parameterization"),
        ({"sampler_persistence_concurrency": 2}, "sampler_persistence_concurrency"),
        ({"stability_info.sampling_mask": "default"}, "stability capture"),
        ({"loom_cfg.cp": 1}, "managed"),
        ({"loom_cfg.ep": 2}, "experts"),
        ({"loom_cfg.fsdp": 3}, "must divide"),
        ({"loom_cfg.microbatch_tokens": 16384}, "microbatch_tokens"),
        ({"loom_cfg.microbatch_tokens": 32769}, "multiple of 4"),
    ],
)
def test_loom_rejects_invalid_layout_before_launch(
    overrides: dict[str, object], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        DeploymentConfig.create(Qwen35Loom(overrides=overrides))
