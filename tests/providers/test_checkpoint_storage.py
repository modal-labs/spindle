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
from spindle.control_plane.service import ControlPlane
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.engines import qwen3_5_4b_full_64k
from spindle.errors import RecordNotFound
from spindle.inference.bulletin import PARAMETRIZATION_FILE, SnapshotBulletin
from spindle.providers.local import InMemoryKeyValueStore, LocalEnginePlatform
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
from tests.support import EchoExecutor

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
        (cp / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": 1,
                    "lora_alpha": 2,
                    "target_modules": ["layer"],
                }
            )
        )
        save_file(
            {
                "base_model.model.layer.lora_A.weight": np.ones(
                    (1, 2), dtype=np.float32
                ),
                "base_model.model.layer.lora_B.weight": np.ones(
                    (2, 1), dtype=np.float32
                ),
            },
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
        monkeypatch.setattr(
            checkpoint_exports,
            "deployment_kv",
            lambda: SimpleNamespace(read=lambda _key: None),
        )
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
                    assert settings["cpu"] == checkpoint_exports.EXPORT_CPU
                    assert settings["memory"] == checkpoint_exports.EXPORT_MEMORY_MIB
                    assert (
                        settings["ephemeral_disk"]
                        == checkpoint_exports.EXPORT_EPHEMERAL_DISK_MIB
                    )
                    assert (
                        settings["max_containers"]
                        == checkpoint_exports.EXPORT_MAX_CONTAINERS
                    )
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
                    *args,
                    allowed_roots=(tmp_path, tmp_path / "bulletin"),
                    **kwargs,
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
                    parsed_config = json.load(config)
                    assert parsed_config["lora_dropout"] == 0.125
                    assert parsed_config["base_model_name_or_path"] == "example/base"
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


def test_export_with_deduplicates_concurrent_callers_and_protects_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        store = InMemoryKeyValueStore()
        monkeypatch.setattr(checkpoint_exports, "shared_kv", lambda: store)
        source = ArchiveSource("/checkpoints/save/run", "gen-1")

        # 1) 4 concurrent callers spawn only 1 worker and share its result.
        release = asyncio.Event()
        spawns = 0

        async def wait_for_result(timeout: float = 45.0) -> str:
            await release.wait()
            return "/shared.tar"

        calls: dict[str, SimpleNamespace] = {}

        async def spawn_one(_source: ArchiveSource) -> SimpleNamespace:
            nonlocal spawns
            spawns += 1
            call = SimpleNamespace(
                object_id=f"fc-{spawns}", get=SimpleNamespace(aio=wait_for_result)
            )
            calls[call.object_id] = call
            return call

        worker = Mock(spawn=SimpleNamespace(aio=spawn_one))
        monkeypatch.setattr(modal.FunctionCall, "from_id", calls.__getitem__)
        tasks = [
            asyncio.create_task(checkpoint_exports.export_with(worker, source))
            for _ in range(4)
        ]
        await asyncio.sleep(0.05)
        release.set()
        results = await asyncio.gather(*tasks)
        assert spawns == 1
        assert results == [Path("/shared.tar")] * 4
        assert await store.list_keys("checkpoint_archive:") == ()

        # 2) Early disconnect leaves the published call_id discoverable.
        disconnect_gate = asyncio.Event()

        async def blocked_get(timeout: float = 45.0) -> str:
            await disconnect_gate.wait()
            return "/after-disconnect.tar"

        call2 = SimpleNamespace(
            object_id="fc-disconnect", get=SimpleNamespace(aio=blocked_get)
        )
        calls["fc-disconnect"] = call2
        worker2 = Mock(spawn=SimpleNamespace(aio=AsyncMock(return_value=call2)))
        first = asyncio.create_task(checkpoint_exports.export_with(worker2, source))
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # Registration survived cancellation; second caller joins without spawning.
        disconnect_gate.set()
        unused_worker = Mock(spawn=SimpleNamespace(aio=AsyncMock()))
        assert await checkpoint_exports.export_with(unused_worker, source) == Path(
            "/after-disconnect.tar"
        )
        unused_worker.spawn.aio.assert_not_awaited()

        # 3) A late waiter finishing after a successor took over cannot erase successor.
        late_gate = asyncio.Event()

        async def slow_old_get(timeout: float = 45.0) -> str:
            await late_gate.wait()
            return "/old.tar"

        old_call = SimpleNamespace(
            object_id="fc-old", get=SimpleNamespace(aio=slow_old_get)
        )
        calls["fc-old"] = old_call
        old_worker = Mock(spawn=SimpleNamespace(aio=AsyncMock(return_value=old_call)))
        late_waiter = asyncio.create_task(
            checkpoint_exports.export_with(old_worker, source)
        )
        await asyncio.sleep(0.05)
        (key,) = await store.list_keys("checkpoint_archive:")
        successor = {"claim": "successor-claim", "call_id": "fc-new", "claimed_at": 1.0}
        await store.put(key, successor)
        late_gate.set()
        assert await late_waiter == Path("/old.tar")
        assert await store.get(key) == successor

    asyncio.run(run())


def test_convert_passes_base_model_revision_and_requires_known_dropout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = tmp_path / "assets"
    model_dir = assets / "org" / "base-model"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text('{"model_type":"qwen3"}')
    (model_dir / ".weights-manifest.json").write_text(
        json.dumps({"commit": "abcdef1234567890"})
    )
    monkeypatch.setattr(checkpoint_exports, "ASSETS", assets)
    monkeypatch.setattr(
        checkpoint_exports,
        "deployment_kv",
        lambda: SimpleNamespace(read=lambda _: None),
    )

    ckpt = tmp_path / "save" / "run"
    (ckpt / "miles" / "adapter_state").mkdir(parents=True)
    (ckpt / "miles" / PARAMETRIZATION_FILE).write_text(
        json.dumps({"format_version": 1, "base_model": "org/base-model"})
    )
    metadata = {
        "backend": "miles",
        "checkpoint_format": "miles_adapter_state",
        "base_model": "org/base-model",
        "engine_definition_id": "retired",
        "lora_dropout": 0.05,
    }
    (ckpt / "metadata.json").write_text(json.dumps(metadata))
    source = ArchiveSource(
        str(ckpt), "gen", definition_id="retired", base_model="org/base-model"
    )

    seen_argv: list[str] = []

    def fake_run(
        argv: list[str], *, cwd: Path | None = None, check: bool = False
    ) -> None:
        assert check and cwd == ckpt
        seen_argv.extend(argv)

    monkeypatch.setattr(checkpoint_exports.subprocess, "run", fake_run)
    plan1 = checkpoint_exports._plan_conversion(ckpt, source=source, asset_path=None)
    checkpoint_exports._convert_with_plan(ckpt, tmp_path / "out", plan=plan1)
    assert seen_argv[2] == "miles"
    assert seen_argv[3] == str(tmp_path / "out")
    assert "--base-model-name-or-path" in seen_argv
    assert (
        seen_argv[seen_argv.index("--base-model-name-or-path") + 1] == "org/base-model"
    )
    assert "--revision" in seen_argv
    assert seen_argv[seen_argv.index("--revision") + 1] == "abcdef1234567890"
    assert seen_argv[seen_argv.index("--lora-dropout") + 1] == "0.05"
    assert (
        plan1.cache_key()["converter_commit"]
        == checkpoint_exports.MILES_CONVERTER_COMMIT
    )

    # Changing base HF config.json changes the cache key digest.
    (model_dir / "config.json").write_text('{"model_type":"qwen3","num_layers":2}')
    plan2 = checkpoint_exports._plan_conversion(ckpt, source=source, asset_path=None)
    assert (
        plan2.cache_key()["hf_config_sha256"] != plan1.cache_key()["hf_config_sha256"]
    )

    # Historical DCP lacking lora_dropout with retired definition fails instead of defaulting to 0.0.
    del metadata["lora_dropout"]
    (ckpt / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="lora_dropout"):
        checkpoint_exports._plan_conversion(ckpt, source=source, asset_path=None)


def test_scoped_durable_ownership_survives_kv_expiry(tmp_path: Path) -> None:
    async def run() -> None:
        checkpoints = ModalCheckpointStorage(Mock(), str(tmp_path / "checkpoints"))
        bulletin = tmp_path / "bulletin"
        snapshots = ModalSamplerStorage(Mock(), str(bulletin))

        def make_plane(owner: str) -> ControlPlane:
            return ControlPlane(
                InMemoryKeyValueStore(),
                LocalEnginePlatform("def-a", EchoExecutor),
                checkpoint_root=checkpoints.root,
                bulletin_root=str(bulletin),
                read_checkpoint_metadata=checkpoints.read_metadata,
                read_sampler_artifact=snapshots.read,
                write_sampler_artifact=snapshots.write,
                list_checkpoints=checkpoints.list,
                delete_checkpoint=checkpoints.delete,
                owner=owner,
                record_checkpoint_owner=checkpoints.record_owner,
                owns_checkpoint=checkpoints.owns,
                checkpoint_has_owner=checkpoints.has_any_owner,
            )

        plane_a = make_plane("scoped-a")
        session = await plane_a.create_session()
        model_id = (
            await plane_a.create_model(
                session_id=session.session_id,
                model_seq_id=0,
                definition_id="def-a",
                spec={"base_model": "org/base"},
            )
        ).model.model_id

        ckpt_dir = tmp_path / "checkpoints" / "save" / model_id
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "base_model": "org/base",
                    "engine_definition_id": "def-a",
                    "parameterization": {"type": "lora"},
                    "lora_config": {"rank": 1},
                }
            )
        )
        (ckpt_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": 1,
                    "lora_alpha": 2,
                    "target_modules": ["gate_proj"],
                }
            )
        )
        save_file(
            {
                "base_model.model.layer.lora_A.weight": np.ones(
                    (1, 2), dtype=np.float32
                ),
                "base_model.model.layer.lora_B.weight": np.ones(
                    (2, 1), dtype=np.float32
                ),
            },
            ckpt_dir / "adapter_model.safetensors",
        )
        SnapshotBulletin(bulletin).publish(VersionRef(model_id, 1), ckpt_dir)
        await snapshots.write(
            SamplerArtifactRecord(
                model_path=f"tinker://{model_id}:train:0/sampler_weights/save",
                model_id=model_id,
                base_model="org/base",
                engine_definition_id="def-a",
                owner="scoped-a",
                publish_version=1,
                export_seq_id=1,
                created_at=1,
            )
        )

        # Fresh plane with the same owner and completely empty KV (post Dict expiry / redeploy).
        redeployed_a = make_plane("scoped-a")
        assert [r["training_run_id"] for r in await redeployed_a.training_runs()] == [
            model_id
        ]
        assert len(await redeployed_a.checkpoints(model_id)) == 1
        assert (
            await redeployed_a.checkpoint_metadata(f"tinker://{model_id}/weights/save")
        )["base_model"] == "org/base"
        archive_path, _ = await redeployed_a.checkpoint_archive(
            model_id, "weights/save"
        )
        assert archive_path.is_file()
        sampler_archive, _ = await redeployed_a.checkpoint_archive(
            f"{model_id}:train:0", "sampler_weights/save"
        )
        assert sampler_archive.is_file()

        # Different owner on the same volumes cannot see, read, restore, delete, or archive.
        plane_b = make_plane("scoped-b")
        assert await plane_b.training_runs() == []
        assert await plane_b.checkpoints(model_id) == []
        with pytest.raises(RecordNotFound):
            await plane_b.checkpoint_metadata(f"tinker://{model_id}/weights/save")
        with pytest.raises(RecordNotFound):
            await plane_b.remove_checkpoint(model_id, "weights/save")
        with pytest.raises(RecordNotFound):
            await plane_b.checkpoint_archive(model_id, "weights/save")
        with pytest.raises(RecordNotFound):
            await plane_b.checkpoint_archive(
                f"{model_id}:train:0", "sampler_weights/save"
            )
        with pytest.raises(RecordNotFound):
            await plane_b.get_sampler_artifact(
                f"tinker://{model_id}:train:0/sampler_weights/save"
            )
        assert ckpt_dir.exists()

    asyncio.run(run())
