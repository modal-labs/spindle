import asyncio
import importlib
import io
import json
import os
import runpy
import tarfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch, sentinel

import httpx
import modal
import numpy as np
import pytest
from safetensors.numpy import save_file
from stitch.types import VersionRef

from spindle.backends.deployment import backend_config
from spindle.checkpoint_archives import ArchiveSource
from spindle.control_plane.deployments import DeploymentRoutes
from spindle.control_plane.records import SamplerArtifactRecord
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.engines import qwen3_5_4b_full_64k
from spindle.inference.bulletin import PARAMETRIZATION_FILE, SnapshotBulletin
from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal import checkpoint_exports, scoped
from spindle.providers.modal.app import PLATFORM
from spindle.providers.modal.checkpoint_storage import (
    CHECKPOINT_ROOT,
    ModalCheckpointStorage,
    _scan_checkpoints,
)
from spindle.providers.modal.deployment_apps import volumes_for
from spindle.providers.modal.sampler_storage import ModalSamplerStorage
from spindle.run import Pool

FULL_DEFINITIONS = (DeploymentConfig.create(load(config_path("qwen35-9b-fft-64k"))),)


def test_checkpoint_storage_creates_one_v2_volume_without_live_lookup() -> None:
    storage_path = Path(__file__).parents[2] / (
        "src/spindle/providers/modal/checkpoint_storage.py"
    )
    with patch.object(
        modal.Volume,
        "from_name",
        return_value=sentinel.checkpoint_volume,
    ) as from_name:
        storage = runpy.run_path(str(storage_path))

    from_name.assert_called_once_with(
        "spindle-checkpoints",
        create_if_missing=True,
        version=2,
    )
    assert storage["CHECKPOINT_ROOT"] == "/checkpoints"


def test_deployments_use_configured_checkpoint_storage():
    for definition in FULL_DEFINITIONS:
        with patch.object(
            modal.Volume, "from_name", side_effect=lambda name, **kwargs: (name, kwargs)
        ):
            volumes = volumes_for(PLATFORM)
        assert volumes[CHECKPOINT_ROOT] == (
            PLATFORM["storage"]["checkpoints"],
            {"create_if_missing": True, "version": 2},
        )
        assert volumes["/bulletin"][0] == PLATFORM["storage"]["bulletin"]
        assert backend_config(definition.recipe)["checkpoint_dir"] == CHECKPOINT_ROOT


def test_same_checkpoint_name_isolated_by_model(tmp_path, monkeypatch) -> None:
    app = importlib.import_module("spindle.providers.modal.app")

    def scan(model_id):
        return _scan_checkpoints(str(tmp_path), model_id)

    monkeypatch.setattr(app, "CHECKPOINT_ROOT", str(tmp_path))
    for relative in ("final/run-a", "final/run-b"):
        checkpoint = tmp_path / relative
        checkpoint.mkdir(parents=True)
        (checkpoint / "metadata.json").write_text("{}")
    (tmp_path / "empty").mkdir()
    (tmp_path / "notes.txt").write_text("notes")
    entries = scan(None)
    assert {(e["model_id"], e["name"]) for e in entries} == {
        ("run-a", "final"),
        ("run-b", "final"),
    }
    assert len(entries) == 2
    assert scan("run-a")[0]["path"] == str(tmp_path / "final/run-a")
    assert scan("missing") == []
    with (
        patch.object(app.checkpoint_volume, "reload"),
        patch.object(app.checkpoint_volume, "commit"),
    ):
        asyncio.run(app._delete_checkpoint(str(tmp_path / "final/run-a")))
    assert scan("run-a") == []
    assert len(scan("run-b")) == 1


def miles_archive_source(tmp_path, asset_path, layout, monkeypatch):
    root = os.getenv("MILES_CONVERTER_ROOT")
    if not root:
        pytest.skip("Set MILES_CONVERTER_ROOT to the pinned Miles source checkout")
    converter = Path(root).resolve() / "tools" / checkpoint_exports.MILES_CONVERTER.name
    monkeypatch.setattr(checkpoint_exports, "MILES_CONVERTER", converter)
    monkeypatch.setenv("PYTHONPATH", str(converter.parents[1]))
    assets = tmp_path / "assets"
    monkeypatch.setattr(checkpoint_exports, "ASSETS", assets)
    model_dir = assets / asset_path
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        '{"model_type":"example_moe","num_experts":3}'
    )
    training = layout == "dcp"
    parent = tmp_path / "state" / "run" if training else tmp_path / "capture"
    adapter = parent / "miles" if training else parent
    adapter.mkdir(parents=True)
    targets, tensors, expected = [], {}, {}
    for compact, expanded in (
        ("w1", "gate_proj"),
        ("w2", "down_proj"),
        ("w3", "up_proj"),
    ):
        prefix = "model.layers.0.mlp.experts."
        targets.append(prefix + expanded)
        for side in "AB":
            shared = side == ("B" if expanded == "down_proj" else "A")
            matrix = (2, 4) if side == "A" else (4, 2)
            shape = (1 if shared else 3, *matrix)
            value = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            value += 32 * len(targets)
            suffix = f".lora_{side}.weight"
            tensors[prefix + (expanded if training else compact) + suffix] = value
            for expert in range(3):
                expected[f"base_model.model.{prefix}{expert}.{expanded}{suffix}"] = (
                    value[0 if shared else expert]
                )
    fields = dict(
        format_version=1,
        base_model="example/base",
        lora_rank=2,
        lora_alpha=4,
        lora_type="canonical_lora",
        target_modules=targets,
        experts_shared_outer_loras=True,
    )
    if layout != "historical-sampler":
        (adapter / PARAMETRIZATION_FILE).write_text(json.dumps(fields))
    if training:
        torch = pytest.importorskip("torch")
        dcp = pytest.importorskip("torch.distributed.checkpoint")
        dcp.save(
            {k: torch.from_numpy(v) for k, v in tensors.items()},
            checkpoint_id=adapter / "adapter_state",
        )
        (parent / "metadata.json").write_text(
            json.dumps(
                dict(
                    backend="miles",
                    engine_definition_id="retired",
                    base_model="example/base",
                    lora_dropout=0.125,
                )
            )
        )
    else:
        (adapter / "adapter_config.json").write_text(
            json.dumps(
                dict(
                    peft_type="LORA",
                    r=2,
                    lora_alpha=4,
                    lora_dropout=0.125,
                    target_modules=targets,
                )
            )
        )
        save_file(tensors, adapter / "adapter_model.safetensors")
        bulletin = SnapshotBulletin(tmp_path / "bulletin")
        ref = VersionRef("run", 1)
        bulletin.publish(ref, adapter)
        assert (bulletin.snapshot_dir(ref) / PARAMETRIZATION_FILE).exists() == (
            layout == "sampler"
        )
    return expected


@pytest.mark.parametrize(
    ("is_scoped", "layout"),
    [
        (False, "portable"),
        (True, "portable"),
        (True, "dcp"),
        (False, "dcp"),
        (False, "sampler"),
        (False, "historical-sampler"),
    ],
)
def test_modal_frontends_download_archives_without_a_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_scoped: bool, layout: str
) -> None:
    engine = qwen3_5_4b_full_64k()
    if layout == "portable":
        expected = None
        cp = tmp_path / "state" / "run"
        cp.mkdir(parents=True)
        (cp / "metadata.json").write_text("{}")
        (cp / "adapter_config.json").write_text("{}")
        save_file(
            {"base_model.model.layer.lora_A.weight": np.ones((1, 1))},
            cp / "adapter_model.safetensors",
        )
    else:
        model = "scoped-weights" if is_scoped else "example/base"
        expected = miles_archive_source(tmp_path, model, layout, monkeypatch)
        if is_scoped:
            engine = replace(
                engine,
                training=replace(
                    engine.training, hf_checkpoint=str(tmp_path / "assets" / model)
                ),
            )

    async def run() -> None:
        shared = importlib.import_module("spindle.providers.modal.app")
        frontend = scoped if is_scoped else shared
        key = "tml-test-archives"
        monkeypatch.setenv("TINKER_API_KEY", key)
        store = InMemoryKeyValueStore({"checkpoint_owner:run": True})
        monkeypatch.setattr(frontend, "shared_kv", lambda: store)
        monkeypatch.setattr(checkpoint_exports, "shared_kv", lambda: store)
        monkeypatch.setattr("spindle.providers.modal.kv.current_app_id", lambda: "test")
        monkeypatch.setattr(modal.Volume, "reload", Mock(aio=AsyncMock()))
        monkeypatch.setattr(modal.Volume, "commit", Mock())
        monkeypatch.setattr(
            modal.Function,
            "get_web_url",
            SimpleNamespace(aio=AsyncMock(return_value="https://downloads.example")),
        )

        monkeypatch.setattr(
            shared, "DEPLOYMENTS", DeploymentRoutes.from_definitions(())
        )
        snapshots = ModalSamplerStorage(Mock(), str(tmp_path / "bulletin"))
        if "sampler" in layout:
            await snapshots.write(
                SamplerArtifactRecord(
                    model_path="tinker://run:train:0/sampler_weights/state",
                    model_id="run",
                    base_model="example/base",
                    engine_definition_id="retired",
                    publish_version=1,
                    export_seq_id=1,
                    created_at=1,
                )
            )

        async def local_export(worker: modal.Function, source: ArchiveSource) -> Path:
            return Path(await asyncio.to_thread(worker.local, source))

        monkeypatch.setattr(frontend, "export_with", local_export)
        if is_scoped:
            monkeypatch.setattr(
                frontend,
                "ModalCheckpointStorage",
                lambda volume: ModalCheckpointStorage(volume, str(tmp_path)),
            )
            function = modal.App.function

            def register_function(app, **settings):
                if settings.get("name") == "export_checkpoint_archive":
                    assert settings["image"] is checkpoint_exports.converter_image
                    assert set(settings["volumes"]) == {
                        "/assets",
                        "/checkpoints",
                        "/bulletin",
                    }
                return function(app, **settings)

            monkeypatch.setattr(modal.App, "function", register_function)
            endpoints = []

            def register(*args: object, **kwargs: object) -> modal.Function:
                endpoint = checkpoint_exports.register_download_endpoint(
                    *args, **kwargs
                )
                endpoints.append(endpoint)
                return endpoint

            monkeypatch.setattr(scoped, "register_download_endpoint", register)
            _, api, *_ = scoped.build_app(
                engine,
                "archive-test",
                "archive-test",
                key,
                1,
                Pool(),
                Pool(),
                "test-checkpoints",
                modal.Secret.from_dict({}),
            )
            (downloads,) = endpoints
        else:
            monkeypatch.setattr(shared, "CHECKPOINT_ROOT", str(tmp_path))
            monkeypatch.setattr(shared, "sampler_storage", snapshots)
            api, downloads = shared.server, shared.archive_downloads

        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api.local()),
                base_url="https://frontend.example",
            ) as client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=downloads.local())
            ) as public,
        ):
            kind = "sampler_weights" if "sampler" in layout else "weights"
            route = f"/api/v1/training_runs/run/checkpoints/{kind}/state/archive"
            assert (await client.get(route)).status_code == 401
            response = await client.get(route, headers={"X-API-Key": key})
            assert response.status_code == 200
            url = response.json()["url"]
            assert url.startswith(
                "https://downloads.example/api/v1/checkpoint_archives/"
            )
            if expected is not None:
                download = await public.get(url)
                download.raise_for_status()
                with tarfile.open(fileobj=io.BytesIO(download.content)) as tar:
                    assert set(tar.getnames()) == {
                        "adapter_model.safetensors",
                        "adapter_config.json",
                        "checkpoint_complete",
                    }
                    config = tar.extractfile("adapter_config.json")
                    weights = tar.extractfile("adapter_model.safetensors")
                    assert weights and config
                    assert json.load(config)["lora_dropout"] == 0.125
                    tensors = pytest.importorskip("safetensors.torch").load(
                        weights.read()
                    )
                    assert tensors.keys() == expected.keys()
                    for name, value in tensors.items():
                        np.testing.assert_array_equal(
                            value.float().numpy(), expected[name]
                        )
            assert (await public.head(url)).status_code == 200
            assert (
                await public.get(url, headers={"Range": "bytes=0-1"})
            ).status_code == 206
            assert (
                await public.get("https://downloads.example" + route)
            ).status_code == 404

    asyncio.run(run())


def test_slow_export_survives_frontend_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        store = InMemoryKeyValueStore()
        monkeypatch.setattr(checkpoint_exports, "shared_kv", lambda: store)
        get = AsyncMock(side_effect=[TimeoutError(), "/completed.tar"])
        call = SimpleNamespace(object_id="fc-export", get=SimpleNamespace(aio=get))
        worker = Mock(spawn=SimpleNamespace(aio=AsyncMock(return_value=call)))
        monkeypatch.setattr(
            modal.FunctionCall, "from_id", {"fc-export": call}.__getitem__
        )
        source = ArchiveSource("/checkpoints/save/run", "generation")
        with pytest.raises(TimeoutError):
            await checkpoint_exports.export_with(worker, source)
        # Only the durable job ID is shared with the next frontend container.
        other_worker = Mock()
        assert await checkpoint_exports.export_with(other_worker, source) == Path(
            "/completed.tar"
        )
        assert await store.list_keys("checkpoint_archive:") == ()

    asyncio.run(run())
