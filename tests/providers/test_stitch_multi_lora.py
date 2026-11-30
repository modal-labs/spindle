"""Focused unit tests for Spindle Multi-LoRA on Stitch 0.1.0."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from stitch import ModeConflictError, Run, RunConfig
from stitch.engine import AdapterStage
from tinker import LoraConfig

from spindle.backends import ModelSpec
from spindle.backends.miles_config import MilesBackendConfig
from spindle.backends.miles_lora import MilesCommandBackend
from spindle.backends.stitch_adapters import (
    StitchAdapterPublisher,
    StitchControlTarget,
)
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.inference.sampling import sample_task
from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal import deployment_apps, lora_pool
from spindle.providers.modal.lora_pool import (
    LoraPoolSpec,
    LoraPoolState,
    build_stitch_run_config,
    sglang_server_args_for_stitch,
    stitch_adapters_root,
)
from tests.support import RoutedTestStore


def _lora_deployment(
    preset: str = "qwen35-9b-lora-16k", **recipe_overrides: object
) -> DeploymentConfig:
    recipe = load(config_path(preset))
    for key, value in recipe_overrides.items():
        setattr(recipe, key, value)
    return DeploymentConfig.create(recipe)


class _FakeMilesRuntime:
    supports_seed = True
    revision = "a" * 40
    checkpoint_format = "miles_adapter_state"

    def __init__(self) -> None:
        self.exported_paths: list[Path] = []

    def load_slot(self, *args: object, **kwargs: object) -> None:
        pass

    def unload_slot(self, *args: object, **kwargs: object) -> None:
        pass

    def export_slot_peft(self, **kwargs: object) -> None:
        destination = Path(str(kwargs["path"]))
        destination.mkdir(parents=True, exist_ok=True)
        self.exported_paths.append(destination)
        (destination / "adapter_model.safetensors").write_bytes(b"peft-weights")
        (destination / "adapter_config.json").write_text(
            json.dumps({"r": kwargs["rank"], "lora_alpha": kwargs["alpha"]}),
            encoding="utf-8",
        )

    def close(self) -> None:
        pass


class _FakeStitchEngine:
    def __init__(self) -> None:
        self.updates: list[tuple[str, str, str]] = []

    def update_lora(
        self, lora_name: str, lora_path: str, weight_version: str
    ) -> dict[str, Any]:
        self.updates.append((lora_name, lora_path, weight_version))
        return {"success": True}

    def unload_lora(self, lora_name: str) -> dict[str, Any]:
        return {"success": True}


@pytest.mark.parametrize("mode", ["in_place", "snapshot"])
def test_lora_run_config_roundtrip_and_volume_isolation(mode: str) -> None:
    row = _lora_deployment(inference_lora_sync_mode=mode, inference_scaleup_window_s=25)
    spec = LoraPoolSpec(row.definition_id, frontend="spindle")

    cfg = build_stitch_run_config(row, spec, image="im-prebuilt-sglang")
    assert RunConfig.from_json(cfg.to_json()) == cfg
    assert cfg.app_name == f"stitch-spindle-lora-{row.definition_id}"
    assert cfg.adapters == stitch_adapters_root("spindle", row.definition_id)
    assert (
        len(
            {
                cfg.mount_of(cfg.checkpoint),
                cfg.mount_of(cfg.versions),
                cfg.mount_of(cfg.adapters),
            }
        )
        == 3
    )
    assert cfg.pool.gpu == ["B200:1", "H200:1"]
    assert cfg.pool.scaleup_window == 25
    assert cfg.pool.autoscale is False
    assert cfg.engine.server_args["--enable-lora"] == ""
    assert "--weight-loader-disable-mmap" not in cfg.engine.server_args


def test_lora_sync_mode_validation_and_server_args() -> None:
    with pytest.raises(ValueError, match="inference_lora_sync_mode"):
        _lora_deployment(inference_lora_sync_mode="mixed")

    in_place = _lora_deployment(inference_lora_sync_mode="in_place")
    snapshot = _lora_deployment(inference_lora_sync_mode="snapshot")
    assert in_place.inference_identity() != snapshot.inference_identity()
    assert in_place.trainer_identity() != snapshot.trainer_identity()

    dsv41_args = sglang_server_args_for_stitch(
        _lora_deployment("deepseek-v41-flash-lora-8k")
    )
    assert "--no-enable-decoder-swa-bounded-replay" in dsv41_args
    assert "--weight-loader-disable-mmap" not in dsv41_args


@pytest.mark.parametrize("mode", ["in_place", "snapshot"])
def test_deploy_lora_pool_creates_run_and_starts_control(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    row = _lora_deployment(inference_lora_sync_mode=mode)
    spec = LoraPoolSpec(row.definition_id, frontend="my-spindle")
    starts: list[tuple[int, str, str | None]] = []

    class FakeClient:
        def __init__(self, url: str, **_: object) -> None:
            self.url = url

        def start(
            self, version: int = 0, *, kind: str = "gpu_delta", mode: str | None = None
        ) -> dict[str, Any]:
            starts.append((version, kind, mode))
            return {
                "inference_url": "https://engines.modal.run",
                "start_id": "sid-1234",
                "adapters_mode": mode,
            }

    monkeypatch.setattr(
        lora_pool,
        "create_run",
        lambda cfg: Run(url="https://control.modal.run", app_name=cfg.app_name),
    )
    monkeypatch.setattr(lora_pool, "StitchClient", FakeClient)

    state = lora_pool.deploy_pool(spec, config=row, image="im-test")
    assert state == LoraPoolState(
        definition_id=row.definition_id,
        frontend="my-spindle",
        app_name=f"stitch-my-spindle-lora-{row.definition_id}",
        run_id=f"my-spindle-lora-{row.definition_id}",
        control_url="https://control.modal.run",
        inference_url="https://engines.modal.run",
        start_id="sid-1234",
        mode=mode,
        adapters_root=spec.adapters_root,
    )
    assert starts == [(-1, "adapters", mode)]


def test_ensure_lora_pool_persists_state_and_pings_keepalive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modal_app = importlib.import_module("spindle.providers.modal.app")
    registry = InMemoryKeyValueStore()
    spec = LoraPoolSpec("qwen35-9b-lora-16k")
    state = LoraPoolState(
        definition_id=spec.definition_id,
        frontend=spec.frontend,
        app_name=spec.app_name,
        run_id=spec.run_id,
        control_url="https://control.modal.run",
        inference_url="https://engines.modal.run",
        start_id="sid-abc",
        mode="in_place",
        adapters_root=spec.adapters_root,
    )
    keepalives: list[tuple[str, str]] = []

    async def fake_keepalive(control_url: str, *, start_id: str) -> dict[str, Any]:
        keepalives.append((control_url, start_id))
        return {"head": -1}

    async def fake_gateway(_: LoraPoolSpec) -> str:
        return state.inference_url

    monkeypatch.setattr(modal_app, "shared_kv", lambda: RoutedTestStore(registry))
    monkeypatch.setattr(modal_app, "deploy_lora_pool", lambda pool: state)
    monkeypatch.setattr(modal_app, "lora_pool_gateway", fake_gateway)
    monkeypatch.setattr(modal_app, "keepalive_stitch_pool", fake_keepalive)
    monkeypatch.setattr(modal_app, "_lora_pool_gateways", {})
    monkeypatch.setattr(modal_app, "_lora_pool_checks", {})
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "tok-id")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "tok-sec")

    assert (
        asyncio.run(modal_app.ensure_lora_pool.local(spec.as_dict()))
        == state.inference_url
    )
    assert asyncio.run(modal_app._ready_lora_pool(spec)) == state.inference_url
    stored = asyncio.run(registry.get(f"lora_pool:{spec.app_name}"))
    assert stored is not None and stored["control_url"] == "https://control.modal.run"
    assert keepalives == [("https://control.modal.run", "sid-abc")]


@pytest.mark.parametrize("mode", ["in_place", "snapshot"])
def test_trainer_publish_matches_stitch_adapter_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    adapters_root = tmp_path / "volume" / "stitch_adapters" / "spindle-lora-qwen"
    local_root = tmp_path / "nvme" / "stitch_adapters" / "spindle-lora-qwen"
    commits: list[int] = []
    published: list[tuple[str, str, str, bool]] = []

    class FakeClient:
        def publish_adapter(
            self,
            path: str,
            *,
            mode: str,
            start: int = -1,
            start_id: str,
            withdrawn: bool = False,
        ) -> dict[str, Any]:
            assert start == -1
            published.append((path, mode, start_id, withdrawn))
            return {"seq": len(published), "path": path}

    publisher = StitchAdapterPublisher(
        adapters_root,
        mode=mode,
        commit=lambda: commits.append(1),
        resolve_control=lambda: StitchControlTarget(
            "https://control.modal.run", "sid-xyz", mode
        ),
        client_factory=lambda _: FakeClient(),  # type: ignore[arg-type, return-value]
    )
    runtime = _FakeMilesRuntime()
    backend = MilesCommandBackend(
        MilesBackendConfig(
            hf_checkpoint="/models/qwen",
            model_type="qwen3-4B",
            actor_num_gpus_per_node=2,
            tensor_model_parallel_size=2,
            max_lora_slots=2,
        ),
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=runtime,
        stitch_publisher=publisher,
    )
    backend.accept_model(
        "model-a",
        ModelSpec(
            base_model="Qwen/Qwen3-4B",
            parameterization="lora",
            lora_config=LoraConfig(rank=8),
        ),
    )
    monkeypatch.setattr(
        hashlib,
        "sha256",
        lambda *a, **k: pytest.fail("Stitch adapter publish must not SHA-256 re-read"),
    )

    pub = backend.capture_sampler_snapshot("model-a", "cap-1", 3)
    assert pub.publish_version == 3
    assert runtime.exported_paths == [
        adapters_root / "model-a" / "sampler_weights" / ".staging-cap-1"
    ]
    backend.publish_sampler_snapshot("cap-1")
    assert commits == [1]

    expected_rel = (
        "model-a/sampler_weights/latest"
        if mode == "in_place"
        else "model-a/sampler_weights/3"
    )
    assert published == [(expected_rel, mode, "sid-xyz", False)]

    stage = AdapterStage(
        local_root=local_root, volume_root=adapters_root, reload=lambda: None
    )
    fake_engine = _FakeStitchEngine()
    assert stage.sync([expected_rel], mode, fake_engine) == {}  # type: ignore[arg-type]
    assert stage.sync(None, mode, fake_engine) == {}  # type: ignore[arg-type]
    if mode == "in_place":
        assert os.path.islink(adapters_root / "model-a" / "sampler_weights" / "latest")
        assert fake_engine.updates[0][0] == "model-a/sampler_weights/latest"
        assert fake_engine.updates[0][2] == "3"
    else:
        assert (
            local_root
            / "model-a"
            / "sampler_weights"
            / "3"
            / "adapter_model.safetensors"
        ).read_bytes() == b"peft-weights"


def test_stitch_publisher_retries_on_409_and_rejects_mixed_mode(tmp_path: Path) -> None:
    targets = iter(
        [
            StitchControlTarget("https://control.modal.run", "stale-sid", "in_place"),
            StitchControlTarget("https://control.modal.run", "fresh-sid", "in_place"),
        ]
    )
    seen: list[str] = []

    class RetryingClient:
        def publish_adapter(
            self,
            path: str,
            *,
            mode: str,
            start: int = -1,
            start_id: str,
            withdrawn: bool = False,
        ) -> dict[str, Any]:
            seen.append(start_id)
            if start_id == "stale-sid":
                raise ModeConflictError("conflict", status_code=409)
            return {"seq": 1, "path": path}

    pub = StitchAdapterPublisher(
        tmp_path / "adapters",
        mode="in_place",
        resolve_control=lambda: next(targets),
        client_factory=lambda _: RetryingClient(),  # type: ignore[arg-type, return-value]
    )
    staging = pub.staging_dir("model-b", "cap-2")
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "adapter_model.safetensors").write_bytes(b"w")
    (staging / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert pub.publish("model-b", 2, staging, capture_id="cap-2")["seq"] == 1
    assert seen == ["stale-sid", "fresh-sid"]

    mixed = StitchAdapterPublisher(
        tmp_path / "adapters",
        mode="in_place",
        resolve_control=lambda: StitchControlTarget(
            "https://control.modal.run", "s", "snapshot"
        ),
    )
    s2 = mixed.staging_dir("model-a", "cap-mix")
    s2.mkdir(parents=True, exist_ok=True)
    (s2 / "adapter_model.safetensors").write_bytes(b"w")
    (s2 / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mixed adapter modes"):
        mixed.publish("model-a", 1, s2, capture_id="cap-mix")


def test_sampler_multi_lora_in_place_and_snapshot_payloads() -> None:
    task = {
        "request_id": "req-1",
        "sampling_session_id": "sess-1",
        "model_id": "model-a",
        "publish_version": 7,
        "latest": True,
        "payload": {
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [10, 20]}]},
            "sampling_params": {"max_tokens": 2, "temperature": 1.0},
        },
    }
    sent: list[dict[str, Any]] = []
    attempts = 0

    def handle_in_place(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        sent.append(json.loads(request.content))
        meta = (
            {
                "finish_reason": "stop",
                "output_token_logprobs": [[-0.1, 41]],
                "weight_version": "6",
            }
            if attempts == 1
            else {
                "finish_reason": "stop",
                "output_token_logprobs": [[-0.1, 41]],
                "weight_version": "8",
                "weight_versions": ["7", "8"],
            }
        )
        return httpx.Response(200, json={"meta_info": meta})

    stats: dict[str, Any] = {}
    asyncio.run(
        sample_task(
            task,
            "http://stitch-engines",
            transport=httpx.MockTransport(handle_in_place),
            stats=stats,
            lora_sync_mode="in_place",
        )
    )
    assert attempts == 2
    assert sent[0]["lora_path"] == "model-a/sampler_weights/latest"
    assert "lora_backfill_paths" not in sent[0]
    assert stats["version_served_start"] == 7 and stats["version_served_end"] == 8

    snap_bodies: list[dict[str, Any]] = []
    snap_stats: dict[str, Any] = {}
    asyncio.run(
        sample_task(
            {**task, "latest": False},
            "http://stitch-engines",
            transport=httpx.MockTransport(
                lambda req: (
                    snap_bodies.append(json.loads(req.content))
                    or httpx.Response(
                        200,
                        json={
                            "meta_info": {
                                "finish_reason": "stop",
                                "output_token_logprobs": [[-0.3, 99]],
                                "weight_version": "-1",
                            }
                        },
                    )
                )
            ),
            stats=snap_stats,
            lora_sync_mode="snapshot",
            lora_adapters_root="/bulletin/stitch_adapters/spindle-lora-qwen",
        )
    )
    assert snap_bodies[0]["lora_path"] == "model-a/sampler_weights/7"
    assert snap_bodies[0]["lora_backfill_paths"] == {
        "model-a/sampler_weights/7": "/bulletin/stitch_adapters/spindle-lora-qwen/model-a/sampler_weights/7"
    }
    assert snap_stats["version_served_start"] == 7


def test_run_trainer_passes_stitch_env_for_lora(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = _lora_deployment(inference_lora_sync_mode="snapshot")
    captured_env: dict[str, str] = {}
    monkeypatch.setattr(deployment_apps, "shared_kv", lambda: "store")
    monkeypatch.setattr(
        deployment_apps,
        "volumes_for",
        lambda _: {"/assets": type("V", (), {"reload": lambda self: None})()},
    )
    monkeypatch.setattr(deployment_apps, "_warm_lora_pool", lambda *a: None)
    monkeypatch.setattr(
        deployment_apps,
        "run_engine_with_backend",
        lambda *a, **kw: captured_env.update(kw["backend_env"]),
    )
    deployment_apps.run_trainer(row, "inst-1")
    spec = LoraPoolSpec(row.definition_id, row.recipe.platform["frontend"])
    assert captured_env["SPINDLE_STITCH_ADAPTERS_ROOT"] == spec.adapters_root
    assert captured_env["SPINDLE_LORA_SYNC_MODE"] == "snapshot"
    assert captured_env["SPINDLE_LORA_POOL_APP_NAME"] == spec.app_name
