import ast
import asyncio
import functools
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import threading
from copy import deepcopy
from types import SimpleNamespace

import httpx
import modal
import pytest

import spindle
import spindle.backends.deployment as backend
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.engines import qwen3_5_4b_full_64k
from spindle.providers.local import InMemoryKeyValueStore
from tests.support import RoutedTestStore
from spindle.providers.modal import (
    deepseek_v41_image,
    deployment_apps,
    deployment_configs,
    ergo_image,
    fft_pool,
    glm53_image,
    inkling2_image,
    inkling2_mini_context_image,
    inkling2_mini_image,
    loom_image,
    lora_pool,
    miles_v011_image,
    miles_v012_image,
    miles_v020_image,
    miles_qwen4_image,
    miles_qwen4_vision_image,
    qwen4_image,
    qwen4_vision_image,
    rollout_image,
    scoped,
)
from spindle.providers.modal.fft_pool import FFTPoolSpec
from spindle.providers.modal.lora_pool import LoraPoolSpec
from spindle.run import Pool as ScopedPool

LINUX_ENV_VALUE_LIMIT = 131_072


def deployment(preset="qwen35-9b-lora-16k"):
    return DeploymentConfig.create(load(config_path(preset)))


class App:
    def __init__(self, name, *, tags):
        self.tags = tags
        self.name = name
        self.functions = {}
        self.servers = {}

    def function(self, **settings):
        def decorate(fn):
            self.functions[settings["name"]] = (settings, fn)
            return fn

        return decorate

    def server(self, **settings):
        def decorate(cls):
            self.servers[settings["name"]] = (settings, cls)
            return cls

        return decorate


@pytest.fixture
def builders(monkeypatch):
    monkeypatch.setattr(modal, "App", App)
    monkeypatch.setattr(modal, "enter", lambda: lambda fn: fn)
    monkeypatch.setattr(modal, "exit", lambda: lambda fn: fn)


@pytest.mark.usefixtures("builders")
def test_scoped_gpu_workers_import_from_their_images() -> None:
    app, *_ = scoped.build_app(
        qwen3_5_4b_full_64k(),
        "test",
        "registry",
        "key",
        1,
        ScopedPool(),
        ScopedPool(),
        "checkpoints",
        modal.Secret.from_dict({}),
    )
    for settings, worker in (app.functions["trainer"], *app.servers.values()):
        assert not settings.get("serialized")
        module = importlib.import_module(worker.__module__)
        assert getattr(module, worker.__qualname__) is worker
    for name, slot, version in [("base_sampler", None, 0), ("latest_sampler", 0, None)]:
        env = app.servers[name][0]["env"]
        sampler = json.loads(env["SPINDLE_SCOPED_SAMPLER"])
        assert (sampler["slot"], sampler["version"]) == (slot, version)


@pytest.mark.parametrize(
    "preset,backend,clients,nproc,gpu",
    [
        ("qwen35-9b-lora-16k", "miles_lora", 6, 1, "H100:4"),
        ("gpt-oss-20b-lora-32k-loom", "loom_lora", 2, 2, "B300:2"),
        ("qwen35-4b-fft-64k", "megatron_fft", 1, 4, ["B300:4", "B200:4"]),
    ],
)
def test_trainer_declaration_and_executor_configuration(
    builders, monkeypatch, preset, backend, clients, nproc, gpu
):
    row = deployment(preset)
    monkeypatch.setattr(modal, "clustered", lambda **_: lambda fn: fn)
    platform = row.recipe.platform
    platform["storage"]["checkpoints"] = "test-custom-checkpoints"
    image = object()
    app, trainer = deployment_apps.build_trainer_app(row, platform, image=image)
    assert app.tags["spindle_role"] == "trainer"
    declaration, _ = app.functions["trainer"]
    for key, value in declaration["env"].items():
        monkeypatch.setenv(key, value)
    assert declaration["gpu"] == gpu
    assert declaration["ephemeral_disk"] is None
    assert declaration["region"] is None
    assert declaration["max_containers"] is None
    assert declaration["single_use_containers"] is True
    assert declaration["image"] is image
    calls = []
    reloaded = []

    monkeypatch.setattr(deployment_apps, "shared_kv", lambda: "store")
    monkeypatch.setattr(
        deployment_apps,
        "deployment_kv",
        lambda *args: SimpleNamespace(read=lambda _name: row.model_dump(mode="json")),
    )
    monkeypatch.setattr(
        deployment_apps,
        "volumes_for",
        lambda spec: {"/assets": SimpleNamespace(reload=lambda: reloaded.append(True))},
    )
    monkeypatch.setattr(
        deployment_apps,
        "run_engine_with_backend",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setenv("SPINDLE_FRONTEND_APP_ID", "previous")
    trainer("instance-a", row.model_dump_json(), "ap-frontend")
    assert os.environ["SPINDLE_FRONTEND_APP_ID"] == "ap-frontend"
    args, kwargs = calls[0]
    assert args == ("store", f"spindle.backends.{backend}:build_executor")
    assert kwargs["revision"] == row.trainer_revision()
    assert kwargs["max_models"] == clients
    assert kwargs["nproc"] == nproc
    if backend == "loom_lora":
        assert kwargs["supported_captures"] == frozenset(
            {"sampling_mask", "sampling_probabilities"}
        )
        assert kwargs["allow_parallel_sampler_persistence"] is True
        assert not kwargs["auto_apply_mask"]
        assert kwargs["capture_store"] is not None
        assert kwargs["backend_env"]["SPINDLE_SAMPLER_PERSISTENCE_CONCURRENCY"] == str(
            row.recipe.sampler_persistence_concurrency
        )
    assert (
        kwargs["backend_env"]["SPINDLE_CHECKPOINT_VOLUME"] == "test-custom-checkpoints"
    )
    assert kwargs["backend_env"]["SPINDLE_BASE_MODEL"] == row.model
    config = json.loads(kwargs["backend_env"]["SPINDLE_BACKEND_CONFIG"])
    assert config[row.recipe.backend]["hf_checkpoint"] == row.asset_path
    assert config["checkpoint_dir"] == "/checkpoints"
    assert reloaded == [True]


@pytest.mark.parametrize(
    ("case", "frontend_app_id", "should_run", "expects_kv_read"),
    [
        ("matching", "ap-frontend", True, True),
        ("stale", "ap-frontend", False, True),
        ("empty_frontend", "", True, False),
        ("registry_error", "ap-frontend", True, True),
    ],
)
def test_trainer_live_registry_check(
    builders, monkeypatch, caplog, case, frontend_app_id, should_run, expects_kv_read
):
    monkeypatch.setenv("SPINDLE_FRONTEND_APP_ID", "")
    row = deployment()
    live = row.model_copy(deep=True)
    live.recipe.trainer_env = {**live.recipe.trainer_env, "BUMP": "1"}
    app, trainer = deployment_apps.build_trainer_app(row, image="test")
    for key, value in app.functions["trainer"][0]["env"].items():
        monkeypatch.setenv(key, value)
    reads = []
    runs = []

    def fake_deployment_kv(*args):
        reads.append(args)
        if case == "registry_error":
            raise RuntimeError("volume unavailable")
        record = live if case == "stale" else row
        return SimpleNamespace(read=lambda _name: record.model_dump(mode="json"))

    monkeypatch.setattr(deployment_apps, "deployment_kv", fake_deployment_kv)
    monkeypatch.setattr(deployment_apps, "log_scheduled_gpus", lambda _role: None)
    monkeypatch.setattr(deployment_apps, "run_trainer", lambda *args: runs.append(args))

    trainer("instance-a", row.model_dump_json(), frontend_app_id)
    assert bool(reads) is expects_kv_read
    assert bool(runs) is should_run
    if case == "registry_error":
        assert "live registry check failed" in caplog.text


@pytest.mark.parametrize("rank", [0, 1])
def test_multinode_trainer_checks_live_registry_only_on_rank_zero(
    builders, monkeypatch, rank
):
    monkeypatch.setenv("SPINDLE_FRONTEND_APP_ID", "")
    row = deployment("qwen38-27b-lora-256k")
    live = row.model_copy(deep=True)
    live.recipe.trainer_env = {**live.recipe.trainer_env, "BUMP": "1"}
    monkeypatch.setattr(modal, "clustered", lambda **_: lambda fn: fn)
    app, trainer = deployment_apps.build_trainer_app(row, image="test")
    for key, value in app.functions["trainer"][0]["env"].items():
        monkeypatch.setenv(key, value)
    reads = []
    runs = []
    monkeypatch.setattr(
        modal.experimental,
        "get_cluster_info",
        lambda: SimpleNamespace(rank=rank),
    )
    monkeypatch.setattr(
        deployment_apps,
        "deployment_kv",
        lambda *args: (
            reads.append(args)
            or SimpleNamespace(read=lambda _name: live.model_dump(mode="json"))
        ),
    )
    monkeypatch.setattr(deployment_apps, "log_scheduled_gpus", lambda _role: None)
    monkeypatch.setattr(deployment_apps, "run_trainer", lambda *args: runs.append(args))

    if rank == 0:
        with pytest.raises(RuntimeError, match="stale trainer call"):
            trainer("instance-a", row.model_dump_json(), "ap-frontend")
        assert len(reads) == 1
        assert runs == []
    else:
        trainer("instance-a", row.model_dump_json(), "ap-frontend")
        assert reads == []
        assert len(runs) == 1


@pytest.mark.parametrize("kind", ["lora", "base", "latest", "pinned"])
def test_pool_starts_native_server_and_correct_sidecar(builders, monkeypatch, kind):
    row = deployment("qwen35-9b-lora-16k" if kind == "lora" else "qwen35-4b-fft-64k")
    pool = (
        LoraPoolSpec(row.definition_id)
        if kind == "lora"
        else (
            FFTPoolSpec.base(row.definition_id)
            if kind == "base"
            else FFTPoolSpec(row.definition_id, "job", kind == "latest", 7)
        )
    )
    row.recipe.trainer_env["TRAINER_ONLY"] = "trainer-only-value"
    app, server = deployment_apps.build_rollout_app(row, pool)
    assert app.tags["spindle_role"] == "inference"
    assert app.tags["_modal_job_type"] == "serving"
    assert app.tags["_modal_framework"] == "sglang"
    assert app.tags["_modal_model_name"] == (
        "qwen3.5-9b-base" if kind == "lora" else "qwen3.5-4b"
    )
    settings, _ = app.servers["Server"]
    assert app.name == pool.app_name
    assert settings["gpu"] == (["B200:1", "H200:1"] if kind == "lora" else "H100:1")
    assert settings["min_containers"] == 0
    assert settings["target_concurrency"] == (128 if kind == "lora" else 32)
    assert settings["env"]["SGLANG_RETURN_ORIGINAL_LOGPROB"] == "1"
    assert settings.get("scaleup_window") is None
    assert "compute_region" not in settings
    assert "routing_region" not in settings

    calls, commands, stops, watches, supervisors = [], [], [], [], []
    process = object()
    monkeypatch.setattr(
        subprocess, "Popen", lambda argv, **kw: commands.append(argv) or process
    )
    monkeypatch.setattr(deployment_apps, "log_scheduled_gpus", lambda role: None)
    monkeypatch.setattr(deployment_apps, "wait_http", lambda *args: None)
    monkeypatch.setattr(
        deployment_apps,
        "supervise_children",
        lambda *args, **kw: supervisors.append((args, kw)),
    )
    monkeypatch.setattr(
        deployment_apps,
        "watch_health",
        lambda *args, **kw: watches.append((args, kw)),
    )
    monkeypatch.setattr(
        deployment_apps,
        "start_lora_sidecar",
        lambda **kw: calls.append(("lora", kw)) or process,
    )
    monkeypatch.setattr(
        deployment_apps,
        "start_fft_sidecar",
        lambda **kw: calls.append(("fft", kw)) or process,
    )
    monkeypatch.setattr(deployment_apps, "terminate", stops.append)
    assert not settings.get("serialized")
    assert not settings["include_source"]
    assert "trainer-only-value" not in settings["env"]["SPINDLE_ROLLOUT_CONFIG"]
    for key, value in settings["env"].items():
        monkeypatch.setenv(key, value)
    worker_class = getattr(
        importlib.import_module(server.__module__), server.__qualname__
    )
    replica = worker_class()
    replica.start()
    assert calls[0][1]["bulletin_volume"] == row.recipe.platform["storage"]["bulletin"]
    assert supervisors == [
        (
            (process, process),
            {
                "stop": replica.shutdown,
                "on_exit": deployment_apps.retire_container,
            },
        )
    ]
    if kind == "lora":
        assert watches == [
            (
                ("http://127.0.0.1:8001/health",),
                {
                    "sidecar": process,
                    "engine": process,
                    "stop": replica.shutdown,
                    "on_unhealthy": deployment_apps.retire_container,
                },
            )
        ]
    else:
        assert watches == []
    assert commands[0][2] == "spindle.inference.sglang"
    assert commands[0][3] == row.asset_path
    native = json.loads(commands[0][4])
    assert native["context_length"] == row.max_context_length
    if kind == "lora":
        assert native["enable_lora"] is True
        assert native["max_lora_rank"] == 32
        assert native["lora_target_modules"] == [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
            "in_proj_qkvz",
            "in_proj_ba",
            "out_proj",
        ]
    else:
        assert native["weight_update_staging"] == "cpu"
        assert native["weight_version"] == "0"
        assert calls[0][1]["run_id"] == pool.model_id
        assert calls[0][1]["pinned_version"] == (
            None if kind == "latest" else 0 if kind == "base" else 7
        )
    replica.stop()
    assert replica.shutdown.is_set()
    assert stops == [process, process]


def test_pool_lookup_uses_definition_name(monkeypatch):
    row = deployment()
    added = deployment("qwen3-8b-lora-32k")
    monkeypatch.setattr(
        deployment_configs,
        "deployment_kv",
        lambda: SimpleNamespace(
            read={item.name: item.model_dump(mode="json") for item in (row, added)}.get
        ),
    )
    saved = deployment_configs.pool_config(row.definition_id)
    assert saved.definition_id == row.definition_id
    assert deployment_configs.pool_config(added.definition_id).model_dump(
        mode="json"
    ) == added.model_dump(mode="json")
    assert deployment_configs.pool_config("missing") is None


def test_startup_failure_is_visible_and_blocks_new_spawns(monkeypatch):
    app = importlib.import_module("spindle.providers.modal.app")
    store = InMemoryKeyValueStore()
    row = deployment()
    monkeypatch.setattr(app, "shared_kv", lambda: RoutedTestStore(store))

    async def run():
        await store.put(
            f"deployment_failure:{row.definition_id}",
            {
                "error": "backend exited with code 1",
                "instance_id": "failed-instance",
                "failed_at": app.time.time(),
            },
        )
        with pytest.raises(
            ValueError, match=r"Trainer startup failed.*failed-instance"
        ):
            await app._spawn_engine(row.definition_id, "new-instance")
        assert await app.deployment_error("legacy") is None

    asyncio.run(run())


def test_real_modal_app_constructs_from_frontend_settings_without_static_configs():
    env = os.environ.copy()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio, importlib, sys, modal
from spindle.providers.modal import deployment_apps, deployment_configs
deployment_apps.image_for = lambda backend, name="": modal.Image.debian_slim()
app = importlib.import_module('spindle.providers.modal.app')
assert app.APP_NAME == 'spindle'
assert deployment_configs.FRONTEND_SETTINGS_ENV in app.TRAINER_DEPLOYMENT_ENV
assert not hasattr(app.DEPLOYMENTS, 'base')
assert not any(name.startswith('spindle.providers.modal.definitions.') for name in sys.modules)
print('constructed')
""",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "constructed" in result.stdout


def test_frontend_settings_keep_env_values_under_linux_limit():
    env = os.environ.copy()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib, modal
from spindle.providers.modal import deployment_apps
deployment_apps.image_for = lambda backend: modal.Image.debian_slim()
app = importlib.import_module('spindle.providers.modal.app')
print(max(len(value) for value in app.TRAINER_DEPLOYMENT_ENV.values()))
""",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    (longest,) = map(int, result.stdout.split())
    assert longest < LINUX_ENV_VALUE_LIMIT


def test_trainer_import_and_deployment_identity(builders, monkeypatch):
    first = deployment()
    app, trainer = deployment_apps.build_trainer_app(first, image="test")
    settings, _ = app.functions["trainer"]
    assert not settings.get("serialized")
    assert not settings["include_source"]
    assert (
        getattr(importlib.import_module(trainer.__module__), trainer.__qualname__)
        is trainer
    )
    for key, value in settings["env"].items():
        monkeypatch.setenv(key, value)
    changed = first.model_copy(deep=True)
    changed.recipe.trainer_timeout_s = 1
    changed.recipe.trainer_gpu = "H200"
    updated, _ = deployment_apps.build_trainer_app(changed, image="test")
    assert updated.functions["trainer"][0]["env"] == settings["env"]
    changed.recipe.name = "other-model"
    with pytest.raises(ValueError, match="trainer settings"):
        trainer("instance", changed.model_dump_json(), "ap-frontend")


@pytest.mark.parametrize("kind", ["lora", "full"])
def test_pool_launch_uses_only_generic_deployment_app(monkeypatch, kind):
    row = deployment("qwen35-9b-lora-16k" if kind == "lora" else "qwen35-4b-fft-64k")
    module = lora_pool if kind == "lora" else fft_pool
    spec = (
        LoraPoolSpec(row.definition_id)
        if kind == "lora"
        else FFTPoolSpec(row.definition_id, "model", True, 0)
    )
    calls = []

    class Pool:
        def __init__(self, *args):
            self.lookups = 0

        def gateway_url(self):
            self.lookups += 1
            if self.lookups == 1:
                raise modal.exception.NotFoundError("not deployed")
            return "https://pool"

    monkeypatch.setattr(module, "ModalFlashPool", Pool)
    monkeypatch.setattr(module.shutil, "which", lambda _: "/bin/modal")
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )
    monkeypatch.delenv("SPINDLE_FRONTEND_APP_ID", raising=False)
    deploy_kwargs = {"config": row}
    if kind == "lora":
        deploy_kwargs["frontend_app_id"] = "ap-frontend"
    assert module.deploy_pool(spec, **deploy_kwargs) == "https://pool"
    command, kwargs = calls[0]
    assert (
        command[command.index("-m") + 1]
        == "spindle.providers.modal.deployment_pool_app"
    )
    assert (
        json.loads(kwargs["env"][deployment_configs.POOL_CONFIG_ENV])["recipe"]["name"]
        == row.name
    )
    if kind == "lora":
        assert kwargs["env"]["SPINDLE_FRONTEND_APP_ID"] == "ap-frontend"
        assert "SPINDLE_FRONTEND_APP_ID" not in os.environ


@pytest.mark.parametrize("kind", ["lora", "full"])
def test_missing_pool_uses_saved_provisioner(monkeypatch, kind):
    row = deployment(
        "qwen35-9b-lora-16k" if kind == "lora" else "qwen35-35b-a3b-fft-64k"
    ).model_copy(update={"trainer_refresh": "abc"})
    monkeypatch.setattr(
        deployment_configs,
        "deployment_kv",
        lambda: SimpleNamespace(read={row.name: row.model_dump(mode="json")}.get),
    )
    module = lora_pool if kind == "lora" else fft_pool
    spec = (
        LoraPoolSpec(row.definition_id)
        if kind == "lora"
        else FFTPoolSpec.base(row.definition_id)
    )
    sent = []

    class MissingPool:
        def __init__(self, *args):
            pass

        def gateway_url(self):
            raise modal.exception.NotFoundError("not deployed")

    monkeypatch.setattr(module, "ModalFlashPool", MissingPool)
    calls = []
    monkeypatch.setattr(
        modal.Function,
        "from_name",
        lambda name, function, **kw: (
            calls.append((name, function))
            or SimpleNamespace(
                remote=lambda record, pool: (
                    sent.append(json.loads(record)) or "https://saved-runtime"
                )
            )
        ),
    )
    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **k: pytest.fail("frontend rebuilt pool")
    )
    assert module.deploy_pool(spec) == "https://saved-runtime"
    assert calls == [(row.inference_app_name, "provision")]
    assert len(sent) == 1
    assert "trainer_refresh" not in sent[0]
    assert "sampler_handles_affinity" not in sent[0]


def test_provisioner_rejects_wrong_settings_and_uses_saved_config(
    builders, monkeypatch
):
    row = deployment()
    app, provision = deployment_apps.build_inference_app(row, image="test")
    assert app.name == row.inference_app_name
    assert app.tags["_modal_source"] == "spindle"
    assert app.tags["spindle_role"] == "inference-provisioner"

    calls = []
    monkeypatch.delenv("SPINDLE_FRONTEND_APP_ID", raising=False)
    monkeypatch.setattr(
        deployment_apps,
        "deploy_lora",
        lambda pool, *, config, platform=None, frontend_app_id=None: (
            calls.append((pool, config, frontend_app_id)) or "https://pool"
        ),
    )
    pool = LoraPoolSpec(row.definition_id)
    assert provision(row.model_dump_json(), pool.as_dict()) == "https://pool"
    assert calls[0][1].name == row.name
    assert calls[0][2] is None
    assert (
        provision(row.model_dump_json(), pool.as_dict(), "ap-frontend")
        == "https://pool"
    )
    assert calls[1][2] == "ap-frontend"
    assert "SPINDLE_FRONTEND_APP_ID" not in os.environ
    changed = row.model_copy(deep=True)
    changed.recipe.name = "other-model"
    with pytest.raises(ValueError, match="inference settings"):
        provision(changed.model_dump_json(), pool.as_dict())


@pytest.mark.parametrize("role", ["trainer", "inference"])
def test_trainer_and_inference_apps_construct_offline(builders, role):
    row = deployment()
    if role == "trainer":
        app, _ = deployment_apps.build_trainer_app(row, image="test")
    else:
        app, _ = deployment_apps.build_inference_app(row, image="test")
    assert app.tags["_modal_source"] == "spindle"
    assert app.tags["_modal_model_name"] == "qwen3.5-9b-base"
    if role == "trainer":
        assert app.tags["_modal_job_type"] == "training_spindle"
        assert app.tags["_modal_framework"] == "miles"
    else:
        assert app.tags["_modal_job_type"] == "serving"
        assert "_modal_framework" not in app.tags
    assert app.name == (
        row.trainer_app_name if role == "trainer" else row.inference_app_name
    )


def test_spawn_passes_job_configuration_to_saved_trainer(monkeypatch):
    app = importlib.import_module("spindle.providers.modal.app")
    row = deployment()
    calls = []

    async def spawn(instance_id, config_json, frontend_app_id):
        calls.append((instance_id, config_json, frontend_app_id))
        return SimpleNamespace(object_id="call-id")

    async def no_error(definition_id):
        return None

    monkeypatch.setattr(app, "deployment_error", no_error)
    monkeypatch.setattr(app, "current_app_id", lambda: "ap-frontend")

    async def module_for(_):
        return row

    monkeypatch.setattr(app, "module_for", module_for)
    monkeypatch.setattr(
        modal.Function,
        "from_name",
        lambda name, function, **kwargs: SimpleNamespace(
            spawn=SimpleNamespace(aio=spawn)
        ),
    )
    assert asyncio.run(app._spawn_engine(row.definition_id, "instance")) == "call-id"
    assert calls == [("instance", row.model_dump_json(), "ap-frontend")]


def test_declared_compute_settings_reach_modal(builders):
    spec = deepcopy(deployment().recipe)
    spec.trainer_timeout_s = 90
    spec.trainer_cpu = 12
    spec.trainer_memory_mib = 123456
    spec.trainer_disk_mib = 600_000
    spec.inference_startup_timeout_s = 90
    spec.inference_min_replicas = 1
    spec.inference_max_replicas = 3
    spec.inference_cpu = 6
    spec.inference_memory_mib = 45000
    spec.inference_disk_mib = 550_000
    row = DeploymentConfig.create(spec)
    trainer_app, _ = deployment_apps.build_trainer_app(row, image="test")
    trainer, _ = trainer_app.functions["trainer"]
    assert (trainer["cpu"], trainer["memory"], trainer["timeout"]) == (12, 123456, 90)
    assert trainer["ephemeral_disk"] == 600_000
    pool_app, _ = deployment_apps.build_rollout_app(
        row, LoraPoolSpec(row.definition_id), image="test"
    )
    server, _ = pool_app.servers["Server"]
    assert (server["cpu"], server["memory"], server["startup_timeout"]) == (
        6,
        45000,
        90,
    )
    assert (server["min_containers"], server["max_containers"]) == (1, 3)
    assert server["ephemeral_disk"] == 550_000


@pytest.mark.parametrize(
    ("sglang_cfg", "target", "expected"),
    [
        ({"dp_size": 2, "max_running_requests": 48}, None, 96),
        ({"attn_dp_size": 2}, None, 64),
        ({"dwdp_size": 2}, None, 64),
        ({"attn_dp_size": 2, "max_running_requests": 7}, None, 6),
        ({"attn_dp_size": 2, "max_running_requests": 7}, 5, 5),
        ({"dp_size": 2}, 40, 40),
    ],
)
def test_rollout_target_concurrency_counts_every_data_parallel_group(
    builders, sglang_cfg: dict, target: int | None, expected: int
) -> None:
    spec = load(config_path("qwen35-4b-fft-64k"))
    spec.inference_gpus_per_node = 2
    spec.inference_target_concurrency = target
    spec.sglang_cfg = sglang_cfg
    row = DeploymentConfig.create(spec)
    app, _ = deployment_apps.build_rollout_app(row, FFTPoolSpec.base(row.definition_id))
    settings, _ = app.servers["Server"]
    assert settings["target_concurrency"] == expected


def test_recipes_select_trainer_images(builders, monkeypatch):
    image_for = deployment_apps.image_for
    assert image_for("miles") is miles_v011_image.image_02_52a7a99
    assert image_for("megatron") is deployment_apps.megatron_image
    assert image_for("sglang") is rollout_image.image_01_c4182b2
    assert (
        image_for("sglang", "sglang-v0.5.23-c4182b2") is rollout_image.image_01_c4182b2
    )
    with pytest.raises(ValueError, match="unknown trainer image"):
        image_for("miles", "missing")
    with pytest.raises(ValueError, match="unknown sampler image"):
        image_for("sglang", "miles-v0.1.1-52a7a99")

    trainer_image = object()
    monkeypatch.setitem(deployment_apps.TRAINER_IMAGES, "trainer-x", trainer_image)
    spec = deepcopy(deployment().recipe)
    spec.trainer_image = "trainer-x"
    row = DeploymentConfig.create(spec)
    trainer_app, _ = deployment_apps.build_trainer_app(row)
    trainer, _ = trainer_app.functions["trainer"]
    assert trainer["image"] is trainer_image


@pytest.mark.parametrize(
    "path",
    sorted(config_path("qwen35-9b-lora-16k").parent.glob("[!_]*.py")),
    ids=lambda path: path.stem,
)
def test_bundled_configs_pin_their_own_images(path, monkeypatch):
    recipe = load(path)
    declared = vars(type(recipe))
    # A pin inherited from a parent config would move whenever the parent is upgraded.
    assert declared.get("trainer_image") and declared.get("inference_image")
    monkeypatch.setattr(deployment_apps.modal, "is_local", lambda: True)
    deployment_apps.image_for(recipe.backend, recipe.trainer_image)
    deployment_apps.image_for("sglang", recipe.inference_image)


UNUSED_IMAGE_WHITELIST = {
    # Restore checkpoints from the original Small 64K offload recipe.
    "miles-v0.2.0-ab5232d-inkling2-pinned",
    # Qwen4 sampler image before rebasing onto sglang-v0.5.23-0c95f1a-qwen4.
    "sglang-v0.5.23-461c0b0-qwen4",
    # Restore Miles LoRA checkpoints saved by Spindle 0.1.7 and earlier.
    "miles-v0.1.1-fdd808c",
    "miles-v0.1.2-f2f8447",
    "miles-v0.1.2-464efc9-glm53",
    # Mini sampler before authenticated adapter loading.
    "sglang-inkling2-mini-4625c44",
    # DeepSeek-V4.1-Flash sampler image in Spindle 0.1.8 and earlier.
    "sglang-v0.5.21-a3e0e17",
    # DeepSeek-V4.1-Flash DSPARK sampler image before the draft metadata fix.
    "sglang-v0.5.23-3db151a",
    # Text-only Qwen3.5 checkpoints, configured by users (docs/deployment-configs.md).
    "miles-v0.2.0-9231c96",
    # GB200 Loom trainers, configured by users (docs/loom.md).
    "loom-v0.3.0-arm64",
}


def test_named_images_are_used_by_bundled_configs():
    registered = set(deployment_apps.TRAINER_IMAGES) | set(
        deployment_apps.SAMPLER_IMAGES
    )
    used = set()
    for path in config_path("qwen35-9b-lora-16k").parent.glob("[!_]*.py"):
        recipe = load(path)
        used.update((recipe.trainer_image, recipe.inference_image))
    unused = registered - used
    assert unused == UNUSED_IMAGE_WHITELIST, (
        f"Unused images: {sorted(unused - UNUSED_IMAGE_WHITELIST)}; "
        f"stale whitelist entries: {sorted(UNUSED_IMAGE_WHITELIST - unused)}"
    )


FORK_IMAGE_MODULES = (
    miles_v011_image,
    miles_v012_image,
    miles_v020_image,
    miles_qwen4_image,
    miles_qwen4_vision_image,
    qwen4_image,
    qwen4_vision_image,
    rollout_image,
    deepseek_v41_image,
    glm53_image,
)
IMAGE_VARIABLE = re.compile(r"\w*image_(\d{2})_([0-9a-f]{7})")
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


def image_assignments(module):
    """Yield (variable, pins) for each `image_NN_<short>` assignment in an image module.

    Pins are the full fork commits written in the assignment and the short
    commits of other `image_NN_<short>` variables it builds on.
    """
    for node in ast.parse(inspect.getsource(module)).body:
        if not isinstance(node, ast.Assign) or not isinstance(
            node.targets[0], ast.Name
        ):
            continue
        if IMAGE_VARIABLE.fullmatch(node.targets[0].id) is None:
            continue
        pins = [
            leaf.value
            for leaf in ast.walk(node.value)
            if isinstance(leaf, ast.Constant) and FULL_COMMIT.fullmatch(str(leaf.value))
        ] + [
            IMAGE_VARIABLE.fullmatch(leaf.id)[2]
            for leaf in ast.walk(node.value)
            if isinstance(leaf, ast.Name) and IMAGE_VARIABLE.fullmatch(leaf.id)
        ]
        yield node.targets[0].id, pins


@pytest.mark.parametrize("module", FORK_IMAGE_MODULES, ids=lambda m: m.__name__)
def test_image_variables_build_the_commit_they_are_named_after(module):
    series = {}
    for variable, pins in image_assignments(module):
        number, short = IMAGE_VARIABLE.fullmatch(variable).groups()
        assert pins and all(pin.startswith(short) for pin in pins), variable
        series.setdefault(variable.removesuffix(f"{number}_{short}"), []).append(number)
    for prefix, numbers in series.items():
        assert numbers == sorted(set(numbers)), prefix


@functools.cache
def fork_branch_head(repository, branch, workdir):
    subprocess.run(
        ["git", "fetch", "--quiet", "--filter=tree:0", "--no-tags", repository, branch],
        cwd=workdir,
        check=True,
    )
    return subprocess.run(
        ["git", "rev-parse", "FETCH_HEAD"],
        cwd=workdir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture(scope="module")
def fork_clone(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("forks")
    subprocess.run(["git", "init", "--quiet"], cwd=workdir, check=True)
    return str(workdir)


@pytest.mark.parametrize(
    ("module", "commit"),
    [
        pytest.param(module, pin, id=f"{module.__name__.rsplit('.', 1)[-1]}-{pin[:7]}")
        for module in FORK_IMAGE_MODULES
        for _, pins in image_assignments(module)
        for pin in pins
        if FULL_COMMIT.fullmatch(pin)
    ],
)
def test_pinned_fork_commits_are_on_the_branch_their_module_names(
    module, commit, fork_clone
):
    names = vars(module)
    repository = names.get("MILES_REPOSITORY", rollout_image.SGLANG_REPOSITORY)
    branch = names.get("MILES_BRANCH") or names["SGLANG_BRANCH"]
    head = fork_branch_head(repository, branch, fork_clone)
    on_branch = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, head],
        cwd=fork_clone,
        capture_output=True,
    )
    assert on_branch.returncode == 0, (
        f"{module.__name__} pins {commit}, which is not on {branch} of {repository}"
    )


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in (*deployment_apps.TRAINER_IMAGES, *deployment_apps.SAMPLER_IMAGES)
        if not name.startswith(("megatron-", "loom-"))
    ],
)
def test_image_names_match_the_fork_commit_they_install(name):
    image = {**deployment_apps.TRAINER_IMAGES, **deployment_apps.SAMPLER_IMAGES}[name]
    if image is ergo_image.trainer_image:
        assert ergo_image.MILES_COMMIT[:7] in name.split("-")
        return
    if image is ergo_image.sampler_image:
        digest = ergo_image.BASE_IMAGE.rsplit("sha256:", 1)[1]
        assert digest[:7] in name.split("-")
        return
    if image is inkling2_mini_context_image.trainer_image:
        assert inkling2_mini_context_image.MILES_COMMIT[:7] in name.split("-")
        return
    if image is inkling2_mini_image.trainer_image:
        assert inkling2_mini_image.MILES_COMMIT[:7] in name.split("-")
        return
    if (
        image is inkling2_mini_image.sampler_image
        or image is inkling2_mini_image.authenticated_sampler_image
    ):
        assert inkling2_mini_image.SGLANG_COMMIT[:7] in name.split("-")
        return
    if image is inkling2_image.image:
        assert inkling2_image.MILES_COMMIT[:7] in name.split("-")
        return
    if image is inkling2_image.context_parallel_image:
        assert inkling2_image.CONTEXT_PARALLEL_MILES_COMMIT[:7] in name.split("-")
        return
    if image is inkling2_image.pinned_offload_image:
        assert inkling2_image.PINNED_OFFLOAD_MILES_COMMIT[:7] in name.split("-")
        return
    if image is inkling2_image.head_lora_inference_image:
        digest = inkling2_image.BASE_IMAGE.rsplit("sha256:", 1)[1]
        assert digest[:7] in name.split("-")
        return
    [path] = [
        f"{module.__name__}.{variable}"
        for module in FORK_IMAGE_MODULES
        for variable, value in vars(module).items()
        if value is image
    ]
    assert IMAGE_VARIABLE.fullmatch(path.rsplit(".", 1)[1])[2] in name.split("-")
    assert name.endswith("-glm53") == ("glm53" in path)


def test_gpu_type_lists_become_modal_fallbacks(builders):
    row = deployment("qwen36-35b-a3b-lora-32k")
    row.recipe.trainer_gpu = ["H200", "B300"]
    row.recipe.inference_gpu = ["H200", "B200"]
    trainer_app, _ = deployment_apps.build_trainer_app(row, image="test")
    pool_app, _ = deployment_apps.build_rollout_app(
        row, LoraPoolSpec(row.definition_id), image="test"
    )
    assert trainer_app.functions["trainer"][0]["gpu"] == ["H200:8", "B300:8"]
    assert pool_app.servers["Server"][0]["gpu"] == ["H200:2", "B200:2"]


def test_deployed_apps_carry_version_tags(builders, monkeypatch):
    monkeypatch.setenv("SPINDLE_COMMIT", "54ba00b8cf90d3bead803e334bfdad56584da548")
    row = deployment()
    apps = [
        deployment_apps.build_trainer_app(row, image="test")[0],
        deployment_apps.build_inference_app(row, image="test")[0],
        deployment_apps.build_rollout_app(
            row, LoraPoolSpec(row.definition_id), image="test"
        )[0],
    ]
    for app in apps:
        assert app.tags["spindle_version"] == spindle.__version__
        assert app.tags["spindle_commit"] == "54ba00b"


def test_gpu_type_lists_survive_saved_config_round_trip():
    recipe = load(config_path("qwen36-35b-a3b-lora-32k"))
    recipe.trainer_gpu = ("H200", "B300")
    saved = DeploymentConfig.model_validate_json(
        DeploymentConfig.create(recipe).model_dump_json()
    )
    assert saved.recipe.trainer_gpu == ["H200", "B300"]
    assert (
        saved.trainer_identity() == DeploymentConfig.create(recipe).trainer_identity()
    )


def test_scheduled_gpus_are_logged(monkeypatch, capsys):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="NVIDIA B300\n" * 8),
    )
    deployment_apps.log_scheduled_gpus("trainer")
    assert capsys.readouterr().out == "spindle trainer scheduled on 8x NVIDIA B300\n"

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    deployment_apps.log_scheduled_gpus("sampler")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("rdma", [False, True])
def test_single_node_trainer_rdma_allocation(builders, monkeypatch, rdma):
    row = deployment()
    row.recipe.trainer_rdma = rdma
    clusters = []

    def clustered(*, size, rdma):
        clusters.append((size, rdma))
        return lambda fn: fn

    monkeypatch.setattr(modal, "clustered", clustered)
    app, _ = deployment_apps.build_trainer_app(row, image="test")
    settings, _ = app.functions["trainer"]
    assert clusters == ([(1, True)] if rdma else [])
    assert settings["experimental_options"] == ({"efa_enabled": True} if rdma else {})
    restored = DeploymentConfig.model_validate_json(row.model_dump_json())
    assert restored.recipe.trainer_rdma == rdma
    assert restored.trainer_identity() == row.trainer_identity()


@pytest.mark.parametrize("rdma", [False, True])
def test_trainer_can_exclude_reserved_capacity(builders, monkeypatch, rdma):
    row = deployment()
    row.recipe.trainer_rdma = rdma
    monkeypatch.setitem(row.recipe.platform["modal"], "exclude_reserved_capacity", True)
    monkeypatch.setattr(modal, "clustered", lambda **_: lambda fn: fn)
    app, _ = deployment_apps.build_trainer_app(row, image="test")
    settings, _ = app.functions["trainer"]
    assert settings["experimental_options"] == (
        {"efa_enabled": True, "exclude_reserved_capacity": True} if rdma else {}
    )


@pytest.mark.parametrize("exclude", [False, True])
@pytest.mark.parametrize("rdma", [False, True])
def test_sampler_can_exclude_reserved_capacity(builders, monkeypatch, exclude, rdma):
    row = deployment()
    original_identity = row.inference_identity()
    row.recipe.platform["modal"]["exclude_reserved_capacity"] = exclude
    row.recipe.inference_rdma = rdma
    allocations = []

    def clustered(*, size, rdma):
        allocations.append((size, rdma))
        return lambda cls: cls

    monkeypatch.setattr(modal, "clustered", clustered)
    app, _ = deployment_apps.build_rollout_app(
        row, LoraPoolSpec(row.definition_id), image="test"
    )
    settings, _ = app.servers["Server"]
    assert settings["experimental_options"] == (
        (
            {"efa_enabled": True}
            | ({"exclude_reserved_capacity": True} if exclude else {})
        )
        if rdma
        else {}
    )
    assert allocations == ([(1, True)] if rdma else [])
    restored = DeploymentConfig.model_validate_json(row.model_dump_json())
    assert restored.recipe.inference_rdma == rdma
    assert (restored.inference_identity() != original_identity) == rdma


def test_multinode_trainer_uses_cluster_launcher(builders, monkeypatch):
    row = deployment("qwen38-27b-lora-256k")
    clusters = []

    def clustered(*, size, rdma):
        clusters.append((size, rdma))

        def decorate(fn):
            return fn

        return decorate

    monkeypatch.setattr(modal, "clustered", clustered)
    app, _ = deployment_apps.build_trainer_app(row, image="test")
    settings, _ = app.functions["trainer"]
    assert clusters == [(2, True)]
    assert settings["gpu"] == "H200:8"
    assert settings["experimental_options"] == {"efa_enabled": True}
    calls = []
    monkeypatch.setattr(deployment_apps, "shared_kv", lambda: "store")
    monkeypatch.setattr(
        deployment_apps,
        "volumes_for",
        lambda _: {"/assets": SimpleNamespace(reload=lambda: None)},
    )
    monkeypatch.setattr(
        deployment_apps,
        "start_trainer_cluster",
        lambda nodes, **kwargs: "10.0.0.1:6379",
    )
    monkeypatch.setattr(
        deployment_apps, "run_engine_with_backend", lambda *a, **kw: calls.append(kw)
    )
    warmed = []
    monkeypatch.setattr(
        modal.Function,
        "from_name",
        lambda app_name, name: SimpleNamespace(
            spawn=lambda spec: warmed.append((app_name, name, spec))
        ),
    )
    deployment_apps.run_trainer(row, "instance")
    assert warmed == [
        (
            row.recipe.platform["frontend"],
            "ensure_lora_pool",
            LoraPoolSpec(row.definition_id).as_dict(),
        )
    ]
    assert calls[0]["backend_env"]["SPINDLE_RAY_ADDRESS"] == "10.0.0.1:6379"
    assert (
        json.loads(calls[0]["backend_env"]["SPINDLE_BACKEND_CONFIG"])["miles"][
            "actor_num_nodes"
        ]
        == 2
    )
    monkeypatch.setattr(deployment_apps, "start_trainer_cluster", lambda *a, **k: None)
    deployment_apps.run_trainer(row, "worker")
    assert len(calls) == 1
    assert len(warmed) == 1


def test_first_sampler_is_held_until_the_trainer_is_ready(monkeypatch):
    statuses = iter([503, 200, 200])
    probes = []
    trainer_ready = threading.Event()

    def health(request):
        probes.append(request.url.path)
        return httpx.Response(next(statuses))

    client = httpx.Client
    monkeypatch.setattr(
        deployment_apps.httpx,
        "Client",
        lambda **kw: client(transport=httpx.MockTransport(health), **kw),
    )
    monkeypatch.setattr(deployment_apps, "proxy_auth_headers", dict)

    def sleep(_):
        if len(probes) == 3:
            trainer_ready.set()

    monkeypatch.setattr(deployment_apps.time, "sleep", sleep)
    deployment_apps._start_first_sampler(
        SimpleNamespace(get=lambda: "https://pool"), 60, trainer_ready
    )
    assert probes == ["/health"] * 3


def test_samplers_keep_sglang_caches_local_unless_the_recipe_moves_them(builders):
    row = deployment()
    app, _ = deployment_apps.build_rollout_app(
        row, LoraPoolSpec(row.definition_id), image="test"
    )
    assert "SGLANG_CACHE_DIR" not in app.servers["Server"][0]["env"]

    row.recipe.inference_env = {"SGLANG_CACHE_DIR": "/tmp/sglang"}
    app, _ = deployment_apps.build_rollout_app(
        row, LoraPoolSpec(row.definition_id), image="test"
    )
    assert app.servers["Server"][0]["env"]["SGLANG_CACHE_DIR"] == "/tmp/sglang"


def test_build_rollout_app_sets_frontend_app_id_env(builders, monkeypatch):
    row = deployment()
    pool = LoraPoolSpec(row.definition_id)
    monkeypatch.delenv("SPINDLE_FRONTEND_APP_ID", raising=False)

    app_unset, _ = deployment_apps.build_rollout_app(row, pool, image="test")
    assert "SPINDLE_FRONTEND_APP_ID" not in app_unset.servers["Server"][0]["env"]

    app, _ = deployment_apps.build_rollout_app(
        row, pool, image="test", frontend_app_id="ap-frontend-123"
    )
    assert (
        app.servers["Server"][0]["env"]["SPINDLE_FRONTEND_APP_ID"] == "ap-frontend-123"
    )
    assert "SPINDLE_FRONTEND_APP_ID" not in os.environ

    monkeypatch.setenv("SPINDLE_FRONTEND_APP_ID", "ap-from-env")
    app_explicit, _ = deployment_apps.build_rollout_app(
        row, pool, image="test", frontend_app_id="ap-frontend-123"
    )
    assert (
        app_explicit.servers["Server"][0]["env"]["SPINDLE_FRONTEND_APP_ID"]
        == "ap-frontend-123"
    )
    app_from_env, _ = deployment_apps.build_rollout_app(row, pool, image="test")
    assert (
        app_from_env.servers["Server"][0]["env"]["SPINDLE_FRONTEND_APP_ID"]
        == "ap-from-env"
    )


def test_launchers_do_not_reparse_backend_config(builders, monkeypatch):
    row = deployment()

    def unexpected(*args, **kwargs):
        pytest.fail("launcher must use the saved resolved settings")

    monkeypatch.setattr(backend, "backend_config", unexpected)
    monkeypatch.setattr(backend, "serving_options", unexpected)
    deployment_apps.build_trainer_app(row, image="test")
    deployment_apps.build_rollout_app(
        row, LoraPoolSpec(row.definition_id), image="test"
    )


def test_assets_volume_supports_read_only_and_rejects_writable_cross_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeVolume:
        def __init__(self, name: str, kwargs: dict[str, object]) -> None:
            self.name = name
            self.kwargs = kwargs
            self.is_read_only = False

        def read_only(self) -> "FakeVolume":
            self.is_read_only = True
            return self

    def fake_from_name(name: str, **kwargs: object) -> FakeVolume:
        calls.append((name, kwargs))
        return FakeVolume(name, kwargs)

    monkeypatch.setattr(modal.Volume, "from_name", staticmethod(fake_from_name))

    platform = deepcopy(deployment().recipe.platform)
    platform["modal"]["environment"] = "train-env"
    platform["storage"]["assets"] = "shared-weights"
    platform["storage"]["assets_environment"] = "inference-env"

    with pytest.raises(ValueError, match="assets_read_only=True"):
        deployment_apps.assets_volume(platform)

    platform["storage"]["assets_read_only"] = True
    volume = deployment_apps.assets_volume(platform)
    assert isinstance(volume, FakeVolume)
    assert volume.is_read_only is True
    assert calls == [
        (
            "shared-weights",
            {"environment_name": "inference-env", "create_if_missing": False},
        )
    ]


def gb200_loom_deployment(
    trainer_image: str = "loom-v0.3.0-arm64",
) -> DeploymentConfig:
    recipe = load(config_path("gpt-oss-20b-lora-32k-loom"))
    recipe.trainer_gpu = "GB200"
    recipe.trainer_gpus_per_node = 4
    recipe.trainer_nodes = 4
    recipe.trainer_image = trainer_image
    recipe.loom_cfg = {"cp": 16, "ep": 16}
    return DeploymentConfig.create(recipe)


def test_gb200_placement_runtime_and_image_validation(
    builders: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = gb200_loom_deployment(trainer_image="loom-v0.3.0")

    clusters: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        modal,
        "clustered",
        lambda *, size, rdma: lambda fn: (clusters.append((size, rdma)), fn)[1],
    )
    monkeypatch.setattr(modal, "is_local", lambda: True)

    monkeypatch.setattr(modal.config, "config", {"function_runtime": "gvisor"})
    with pytest.raises(ValueError, match="MODAL_FUNCTION_RUNTIME=runc"):
        deployment_apps.build_trainer_app(row)

    monkeypatch.setattr(modal.config, "config", {"function_runtime": "runc"})
    with pytest.raises(ValueError, match="Set trainer_image to 'loom"):
        deployment_apps.build_trainer_app(row)
    clusters.clear()

    for trainer_image in ("", "loom-v0.3.0-arm64"):
        row = gb200_loom_deployment(trainer_image=trainer_image)
        app, _ = deployment_apps.build_trainer_app(row)
        settings, _ = app.functions["trainer"]
        assert clusters.pop() == (4, True)
        assert settings["gpu"] == "GB200:4"
        assert settings["experimental_options"] == {"fabric_size": 4}
        assert settings["image"] is loom_image.arm64_image

    # Single-host GB200 with trainer_rdma=True must never request AWS EFA.
    assert (
        deployment_apps.trainer_experimental_options(
            True, row.recipe.platform, fabric_size=None, gb200=True
        )
        == {}
    )

    with pytest.raises(ValueError, match="only run on GB200"):
        deployment_apps._resolve_trainer_image_name(
            "loom", "loom-v0.3.0-arm64", gb200=False
        )
    assert (
        deployment_apps._resolve_trainer_image_name("miles", "pkg.mod:img", gb200=True)
        == "pkg.mod:img"
    )


def test_multihost_torchrun_trainer_skips_ray_and_separates_head_and_follower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = gb200_loom_deployment()

    reloads: list[bool] = []
    warmed: list[str] = []
    head_calls: list[dict[str, object]] = []
    follower_calls: list[dict[str, object]] = []

    monkeypatch.setattr(deployment_apps, "shared_kv", lambda: "store")
    monkeypatch.setattr(
        deployment_apps,
        "volumes_for",
        lambda _: {"/assets": SimpleNamespace(reload=lambda: reloads.append(True))},
    )
    monkeypatch.setattr(
        deployment_apps,
        "start_trainer_cluster",
        lambda *a, **kw: pytest.fail("multi-host torchrun trainer must not start Ray"),
    )
    monkeypatch.setattr(
        deployment_apps,
        "_warm_lora_pool",
        lambda _f, d, _ready: warmed.append(d.definition_id),
    )
    monkeypatch.setattr(
        deployment_apps,
        "run_engine_with_backend",
        lambda *a, **kw: head_calls.append(kw),
    )
    monkeypatch.setattr(
        deployment_apps,
        "run_backend_follower_host",
        lambda *a, **kw: follower_calls.append(kw),
    )

    head_cluster = deployment_apps.TorchrunCluster(
        nodes=4,
        node_rank=0,
        master_addr="2001:db8::1",
        host_addresses=("2001:db8::1",),
        fabric_peers=(0, 1, 2, 3),
    )
    monkeypatch.setattr(
        deployment_apps, "discover_torchrun_cluster", lambda *a, **kw: head_cluster
    )
    deployment_apps.run_trainer(row, "inst-head")
    assert len(head_calls) == 1
    assert head_calls[0]["cluster"] == head_cluster
    assert head_calls[0]["nproc"] == 4
    assert warmed == [row.definition_id]
    assert not follower_calls

    follower_cluster = deployment_apps.TorchrunCluster(
        nodes=4,
        node_rank=2,
        master_addr="2001:db8::1",
        host_addresses=("2001:db8::3",),
        fabric_peers=(0, 1, 2, 3),
    )
    monkeypatch.setattr(
        deployment_apps, "discover_torchrun_cluster", lambda *a, **kw: follower_cluster
    )
    deployment_apps.run_trainer(row, "inst-follower")
    assert len(follower_calls) == 1
    assert follower_calls[0]["cluster"] == follower_cluster
    assert follower_calls[0]["nproc"] == 4
    assert len(warmed) == 1
    assert len(reloads) == 2
