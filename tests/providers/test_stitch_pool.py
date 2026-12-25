import json
import os
import socket
import subprocess
import sys
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from stitch import RunConfig
from stitch.sglang import SGLang

from spindle.deployments import DeploymentConfig, config_path, load
from spindle.inference import sglang_plugin
from spindle.providers.modal.deployment_configs import (
    FRONTEND_SETTINGS_ENV,
    PLATFORM_ENV,
    POOL_CONFIG_ENV,
)
from spindle.providers.modal.lora_pool import LoraPoolSpec
from spindle.providers.modal.sampler_storage import BULLETIN_ROOT
from spindle.providers.modal.stitch_pool import WARMUP_REQUESTS, run_config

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
    assert run.engine.env[sglang_plugin.ADAPTERS_ENV] == run.adapters
    assert run.engine.env["SGLANG_LORA_BACKFILL_ROOTS"] == run.adapters
    options = json.loads(run.engine.env[sglang_plugin.OPTIONS_ENV])
    queued = options.get("max_queued_requests")
    assert queued is None or queued >= WARMUP_REQUESTS
    assert options == {
        **config.inference_settings,
        **({} if queued is None else {"max_queued_requests": queued}),
    }
    assert run.pool.target_concurrency == (
        config.recipe.inference_target_concurrency or options["max_running_requests"]
    )
    observed = run.engine.env.get("SGLANG_SPINDLE_ROUTING_OBSERVATIONS")
    assert (observed == "1") == (config.recipe.inference_lora_routing == "cache_wait")


def test_warmup_requests_matches_the_batch_stitch_sends() -> None:
    batches = []
    SGLang.warm_up(SimpleNamespace(_post=lambda path, body: batches.append(body)))
    assert [len(body["text"]) for body in batches] == [WARMUP_REQUESTS]


@pytest.mark.parametrize(
    ("configured", "served"), [(8, 16), (16, 16), (64, 64), (None, None)]
)
def test_sampler_queue_holds_stitchs_warmup_batch(
    caplog: pytest.LogCaptureFixture, configured: int | None, served: int | None
) -> None:
    recipe = load(config_path("gpt-oss-20b-lora-32k"))
    recipe.sglang_cfg["max_queued_requests"] = configured
    run = stitch_run(DeploymentConfig.create(recipe))
    options = json.loads(run.engine.env[sglang_plugin.OPTIONS_ENV])
    assert options["max_queued_requests"] == served
    raised = "max_queued_requests=8; using 16" in caplog.text
    assert raised is (configured == 8)


@pytest.mark.parametrize("shared", [False, True])
def test_pool_app_builds_stitchs_app_from_the_deployed_config(shared: bool) -> None:
    config = DeploymentConfig.create(load(config_path("qwen35-9b-lora-16k")))
    platform = deepcopy(config.recipe.platform)
    if shared:
        platform["storage"].update(assets_environment="weights", assets_read_only=True)
    code = """
import modal
from collections.abc import Callable
from typing import Any
from types import SimpleNamespace
from spindle.providers.modal import deployment_apps
from spindle.providers.modal.deployment_configs import platform_from_env

modal.App.lookup = lambda name, **_: name
modal.Image.build = lambda self, app: SimpleNamespace(object_id="im-1")
platform = platform_from_env()
server = modal.App.server
mounts = {}
def capture(self: modal.App, **options: Any) -> Callable[..., modal.Server]:
    mounts.update(options["volumes"])
    return server(self, **options)
modal.App.server = capture
if platform["storage"].get("assets_environment"):
    expected = deployment_apps.assets_volume(platform)
    deployment_apps.assets_volume = lambda platform: expected
from spindle.providers.modal.stitch_pool_app import app, _server_with_assets
assert modal.App.server is capture
if platform["storage"].get("assets_environment"):
    assert mounts["/assets"] is expected
    assert mounts["/checkpoints"] is not expected
    try:
        _server_with_assets(capture, expected)(app, volumes={"/checkpoints": expected})
    except RuntimeError as error:
        assert "/assets" in str(error)
    else:
        raise AssertionError("deployed without the shared assets mount")
print(app.name, sorted(app.registered_functions), app.registered_classes.keys())
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            POOL_CONFIG_ENV: config.model_dump_json(),
            FRONTEND_SETTINGS_ENV: "",
            PLATFORM_ENV: json.dumps(platform),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("stitch-spindle-lora-qwen35-9b-lora-16k ")
    assert "EnginePool" in result.stdout
    assert "Control" in result.stdout


# The parts of SGLang that start a server, with its handling of plugin errors.
FAKE_SGLANG = {
    "launch_server.py": """
import sys
import uvicorn
from sglang.srt.entrypoints.http_server import app
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args

load_plugins()
args = prepare_server_args(sys.argv[1:])
uvicorn.run(app, port=int(args.port))
""",
    "srt/plugins.py": """
import logging
import os
from importlib.metadata import entry_points

def load_plugins():
    allowed = os.environ.get("SGLANG_PLUGINS")
    for entry in entry_points(group="sglang.srt.plugins"):
        if allowed and entry.name not in allowed.split(","):
            continue
        try:
            entry.load()()
        except Exception:
            logging.exception("Failed to load plugin %s", entry.name)
""",
    "srt/server_args.py": """
from argparse import ArgumentParser
from dataclasses import dataclass

FLAGS = (
    "admin-api-key decode-log-interval dist-timeout enable-cache-report enable-lora "
    "enable-metrics host max-loras-per-batch model-loader-extra-config model-path port "
    "tokenizer-backend weight-version"
)

@dataclass
class ServerArgs:
    port: str
    admin_api_key: str

    @staticmethod
    def add_cli_args(parser):
        for flag in FLAGS.split():
            parser.add_argument(f"--{flag}", nargs="?")

    @classmethod
    def from_cli_args(cls, args):
        return cls(args.port, args.admin_api_key)

def prepare_server_args(argv):
    parser = ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return ServerArgs.from_cli_args(parser.parse_args(argv))
""",
    "srt/entrypoints/http_server.py": """
from fastapi import FastAPI

app = FastAPI()

@app.get("/health")
def health():
    return "ok"
""",
}


@pytest.fixture
def replica(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[dict[str, str]], SGLang]:
    """Start replicas the way Stitch does, from an image with the plugin installed."""
    for name, source in FAKE_SGLANG.items():
        path = tmp_path / "sglang" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    sglang_plugin.install(tmp_path, tmp_path)
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("MODAL_SERVER_URL", "http://127.0.0.1:9")
    run = stitch_run(DeploymentConfig.create(load(config_path("qwen35-9b-lora-16k"))))

    def create(env: dict[str, str]) -> SGLang:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        options = {sglang_plugin.OPTIONS_ENV: "{}"}
        engine = replace(run.engine, env={**run.engine.env, **options, **env})
        sglang = SGLang("/model", -1, port, engine, startup_timeout=30, engine_id="a")
        sglang.endpoint.health_poll_interval = 0.1
        return sglang

    return create


def test_a_replica_with_the_lora_server_becomes_ready(
    replica: Callable[[dict[str, str]], SGLang],
) -> None:
    sglang = replica({})
    assert sglang.endpoint.extra_env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] == "1"
    sglang.start()
    try:
        response = httpx.get(f"{sglang.endpoint.base_url}/routing-state")
        assert response.json()["active"] == 0
    finally:
        sglang.stop()


@pytest.mark.parametrize("failure", ["skipped", "import error"])
def test_a_replica_without_the_lora_server_never_becomes_ready(
    replica: Callable[[dict[str, str]], SGLang], tmp_path: Path, failure: str
) -> None:
    env = {}
    if failure == "skipped":
        env["SGLANG_PLUGINS"] = "other"
    else:
        [entry_points] = tmp_path.glob("*.dist-info/entry_points.txt")
        entry_points.write_text("[sglang.srt.plugins]\nspindle = missing:activate\n")
    with pytest.raises(subprocess.CalledProcessError):
        replica(env).start()
