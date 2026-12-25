import json
import os
import subprocess
import sys

import pytest
from stitch import RunConfig

from spindle.deployments import DeploymentConfig, config_path, load
from spindle.inference import sglang_plugin
from spindle.providers.modal.deployment_configs import PLATFORM_ENV, POOL_CONFIG_ENV
from spindle.providers.modal.lora_pool import LoraPoolSpec
from spindle.providers.modal.sampler_storage import BULLETIN_ROOT
from spindle.providers.modal.stitch_pool import run_config

RECIPES = sorted(
    path.stem for path in config_path("qwen35-9b-lora-16k").parent.glob("[!_]*.py")
)


def stitch_run(config: DeploymentConfig) -> RunConfig:
    pool = LoraPoolSpec.of(config, "spindle")
    return run_config(config, pool, config.recipe.platform, "im-1")


@pytest.mark.parametrize("name", RECIPES)
def test_every_bundled_lora_recipe_describes_a_stitch_run(name: str) -> None:
    config = DeploymentConfig.create(load(config_path(name)))
    if config.parameterization != "lora":
        assert not config.stitch_lora_pool
        return
    config.check_app_names()
    run = stitch_run(config)
    assert RunConfig.from_json(run.to_json()) == run
    assert run.app_name == LoraPoolSpec.of(config, "spindle").app_name
    assert run.checkpoint == config.asset_path
    assert run.adapters == BULLETIN_ROOT
    options = json.loads(run.engine.env[sglang_plugin.OPTIONS_ENV])
    assert options == config.inference_settings
    assert run.pool.target_concurrency == (
        config.recipe.inference_target_concurrency or options["max_running_requests"]
    )
    observed = run.engine.env.get("SGLANG_SPINDLE_ROUTING_OBSERVATIONS")
    assert (observed == "1") == (config.recipe.inference_lora_routing == "cache_wait")


@pytest.mark.parametrize(
    ("fields", "options", "message"),
    [
        ({"inference_rdma": True}, {}, "inference_rdma"),
        ({}, {"tokenizer_worker_num": 2}, "one SGLang tokenizer worker"),
    ],
)
def test_settings_the_lora_server_cannot_honor_are_rejected(
    fields: dict, options: dict, message: str
) -> None:
    recipe = load(config_path("qwen35-9b-lora-16k"))
    for field, value in fields.items():
        setattr(recipe, field, value)
    recipe.sglang_cfg = {**recipe.sglang_cfg, **options}
    with pytest.raises(ValueError, match=message):
        stitch_run(DeploymentConfig.create(recipe))


def test_pool_app_builds_stitchs_app_from_the_deployed_config() -> None:
    config = DeploymentConfig.create(load(config_path("qwen35-9b-lora-16k")))
    code = """
import modal
from types import SimpleNamespace
modal.App.lookup = lambda name, **_: name
modal.Image.build = lambda self, app: SimpleNamespace(object_id="im-1")
from spindle.providers.modal.stitch_pool_app import app
print(app.name, sorted(app.registered_functions), app.registered_classes.keys())
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            POOL_CONFIG_ENV: config.model_dump_json(),
            PLATFORM_ENV: json.dumps(config.recipe.platform),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("stitch-spindle-lora-qwen35-9b-lora-16k ")
    assert "EnginePool" in result.stdout
    assert "Control" in result.stdout
