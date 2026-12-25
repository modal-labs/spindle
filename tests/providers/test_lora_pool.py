import json
import subprocess
from types import SimpleNamespace

import modal
import pytest

from spindle.deployments import DeploymentConfig, config_path, load
from spindle.providers.modal import lora_pool
from spindle.providers.modal.deployment_configs import PLATFORM_ENV, POOL_CONFIG_ENV
from spindle.providers.modal.lora_pool import LoraPoolSpec


def test_lora_pool_is_shared_by_every_adapter_for_definition() -> None:
    first = LoraPoolSpec("qwen35-9b-lora-16k")
    assert LoraPoolSpec.from_dict(first.as_dict()) == first
    assert first.app_name == "stitch-spindle-lora-qwen35-9b-lora-16k"
    named = LoraPoolSpec("qwen35-9b-lora-16k", "my-spindle")
    assert named.app_name == "stitch-my-spindle-lora-qwen35-9b-lora-16k"
    assert LoraPoolSpec.from_dict(named.as_dict()) == named


def test_pools_recorded_before_stitch_0_1_keep_their_app() -> None:
    spec = LoraPoolSpec.from_dict({"definition_id": "old", "frontend": "my-spindle"})
    assert (spec.app_name, spec.server_name) == ("my-spindle-lora-old", "Server")
    assert LoraPoolSpec.from_dict(spec.as_dict()) == spec
    config = DeploymentConfig.create(load(config_path("qwen35-9b-lora-16k")))
    with pytest.raises(RuntimeError, match="Finish `spindle deploy`"):
        lora_pool.deploy_pool(spec, config, config.recipe.platform)


def test_deploy_pool_deploys_the_configs_stitch_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = DeploymentConfig.create(load(config_path("qwen35-9b-lora-16k")))
    platform = config.recipe.platform
    platform["modal"]["environment"] = "dev"
    commands, tags = [], []
    monkeypatch.setenv("SPINDLE_COMMIT", "54ba00b")
    monkeypatch.setattr(
        lora_pool.subprocess,
        "run",
        lambda command, **kw: commands.append((command, kw)),
    )
    monkeypatch.setattr(
        modal.App,
        "lookup",
        lambda name, environment_name: SimpleNamespace(
            set_tags=lambda values: tags.append((name, environment_name, values))
        ),
    )
    spec = LoraPoolSpec.of(config, "spindle")
    lora_pool.deploy_pool(spec, config, platform)
    [(command, options)] = commands
    assert command[1:6] == [
        "-m",
        "modal",
        "deploy",
        "-m",
        "spindle.providers.modal.stitch_pool_app",
    ]
    assert command[command.index("--name") + 1] == spec.app_name
    assert command[command.index("--env") + 1] == "dev"
    saved = DeploymentConfig.model_validate_json(options["env"][POOL_CONFIG_ENV])
    assert saved.inference_identity() == config.inference_identity()
    assert json.loads(options["env"][PLATFORM_ENV]) == platform
    [(name, environment, values)] = tags
    assert (name, environment) == (spec.app_name, "dev")
    assert values["spindle_role"] == "inference"


def test_stop_already_stopped_lora_pool_succeeds_but_real_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lora_pool.shutil, "which", lambda _: "/bin/modal")
    result = subprocess.CompletedProcess(
        [], 1, "", "App is already stopped. (Stopped yesterday).\n"
    )
    monkeypatch.setattr(lora_pool.subprocess, "run", lambda *args, **kwargs: result)
    spec = LoraPoolSpec("qwen35-9b-lora-16k", stitch=False)
    lora_pool.stop_pool(spec)
    result.stderr = "authentication failed"
    with pytest.raises(subprocess.CalledProcessError):
        lora_pool.stop_pool(spec)


def test_stopping_a_stitch_pool_clears_its_run(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped = []
    monkeypatch.setattr(
        lora_pool, "stop_run", lambda run_id, **kw: stopped.append((run_id, kw))
    )
    lora_pool.stop_pool(LoraPoolSpec("qwen35-9b-lora-16k"), "dev")
    assert stopped == [("spindle-lora-qwen35-9b-lora-16k", {"environment": "dev"})]
