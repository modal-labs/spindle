import asyncio
import importlib
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch, sentinel

import httpx
import modal
import pytest

from spindle.backends.deployment import backend_config
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.checkpoint_archives import ArchiveSource
from spindle.engines import qwen3_5_4b_full_64k
from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal import checkpoint_exports, scoped
from spindle.providers.modal.app import PLATFORM
from spindle.providers.modal.checkpoint_storage import (
    CHECKPOINT_ROOT,
    ModalCheckpointStorage,
    _scan_checkpoints,
)
from spindle.providers.modal.deployment_apps import volumes_for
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


@pytest.mark.parametrize("is_scoped", [False, True], ids=["shared", "scoped"])
def test_modal_frontends_issue_urls_on_public_archive_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_scoped: bool
) -> None:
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

        async def local_export(worker: modal.Function, source: ArchiveSource) -> Path:
            return Path(await asyncio.to_thread(worker.local, source))

        monkeypatch.setattr(frontend, "export_with", local_export)
        cp = tmp_path / "state" / "run"
        cp.mkdir(parents=True)
        (cp / "metadata.json").write_text("{}")
        (cp / "adapter_config.json").write_text("{}")
        (cp / "adapter_model.safetensors").write_bytes(b"adapter")
        if is_scoped:
            monkeypatch.setattr(
                frontend,
                "ModalCheckpointStorage",
                lambda volume: ModalCheckpointStorage(volume, str(tmp_path)),
            )
            endpoints = []

            def register(*args: object, **kwargs: object) -> modal.Function:
                endpoint = checkpoint_exports.register_download_endpoint(
                    *args, **kwargs
                )
                endpoints.append(endpoint)
                return endpoint

            monkeypatch.setattr(scoped, "register_download_endpoint", register)
            _, api, *_ = scoped.build_app(
                qwen3_5_4b_full_64k(),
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
            route = "/api/v1/training_runs/run/checkpoints/weights/state/archive"
            assert (await client.get(route)).status_code == 401
            response = await client.get(route, headers={"X-API-Key": key})
            assert response.status_code == 200
            url = response.json()["url"]
            assert url.startswith(
                "https://downloads.example/api/v1/checkpoint_archives/"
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
