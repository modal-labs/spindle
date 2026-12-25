import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.control_plane import http as control_http
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.local import InMemoryKeyValueStore, LocalEnginePlatform
from spindle.providers.modal.sampler_storage import ModalSamplerStorage
from spindle.weight_sync.types import VersionRef
from tests.control_plane.test_http import DEFINITIONS
from tests.control_plane.test_sampler_exports import (
    BASE_MODEL,
    DEFINITION,
    VersionedExecutor,
)

API_KEY = "tml-test"
ADAPTER = {
    "adapter_model.safetensors": b"tensors" * 1000,
    "adapter_config.json": json.dumps({"r": 8}).encode(),
}


def local_volume(root: Path) -> Mock:
    async def read_file(path: str) -> AsyncIterator[bytes]:
        data = (root / path).read_bytes()
        for start in range(0, len(data), 1024):
            yield data[start : start + 1024]

    return Mock(read_file=SimpleNamespace(aio=read_file))


async def serve(tmp_path: Path, spec: dict) -> tuple[httpx.AsyncClient, str]:
    storage = ModalSamplerStorage(local_volume(tmp_path), str(tmp_path))
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        LocalEnginePlatform(DEFINITION, VersionedExecutor),
        read_sampler_artifact=storage.read,
        write_sampler_artifact=storage.write,
    )
    session = await plane.create_session()
    creation = await plane.create_model(
        session_id=session.session_id,
        model_seq_id=0,
        definition_id=DEFINITION,
        spec=spec,
    )
    await plane.retrieve(creation.request_id)
    app = create_control_plane_app(
        plane,
        DEFINITIONS,
        api_key=API_KEY,
        retrieve_window=1.0,
        external_weights=storage,
    )
    client = httpx.AsyncClient(
        base_url="http://control-plane",
        headers={"X-API-Key": API_KEY},
        transport=httpx.ASGITransport(app=app),
    )
    return client, creation.model.model_id


def test_external_weights_download_through_signed_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        client, model_id = await serve(
            tmp_path, {"base_model": BASE_MODEL, "lora_config": {"rank": 8}}
        )
        source = tmp_path / "source"
        source.mkdir()
        for name, data in ADAPTER.items():
            (source / name).write_bytes(data)
        SnapshotBulletin(tmp_path).publish(VersionRef(model_id, 7), source)

        saved = await client.post(
            "/api/v1/save_weights_external",
            json={"model_id": model_id, "seq_id": 1, "path": "final"},
        )
        result = await client.post(
            "/api/v1/retrieve_future", json={"request_id": saved.json()["request_id"]}
        )
        path = f"tinker://{model_id}:train:0/external_weights/final"
        assert result.json() == {"type": "save_weights_external", "path": path}
        assert (
            tmp_path / "external_weights" / f"{model_id}:train:0" / "final"
        ).is_dir()

        checkpoint = f"/api/v1/training_runs/{model_id}:train:0/checkpoints"
        listing = (
            await client.get(
                f"{checkpoint}/external_weights/final/external_weights_urls"
            )
        ).json()
        assert set(listing["urls"]) == set(ADAPTER)
        anonymous = httpx.AsyncClient(transport=client._transport)
        for name, url in listing["urls"].items():
            response = await anonymous.get(url)
            assert response.content == ADAPTER[name]
            assert response.headers["content-length"] == str(len(ADAPTER[name]))
            forged = url[:-2] + ("AA" if not url.endswith("AA") else "BB")
            assert (await anonymous.get(forged)).status_code == 403

        info = await client.post("/api/v1/weights_info", json={"tinker_path": path})
        assert info.json() == {
            "base_model": BASE_MODEL,
            "is_lora": True,
            "lora_rank": 8,
        }

        monkeypatch.setattr(control_http, "EXTERNAL_WEIGHTS_URL_TTL_S", -1.0)
        expired = (
            await client.get(
                f"{checkpoint}/external_weights/final/external_weights_urls"
            )
        ).json()
        for url in expired["urls"].values():
            assert (await anonymous.get(url)).status_code == 403

        sampler = await client.get(
            f"{checkpoint}/sampler_weights/final/external_weights_urls"
        )
        assert sampler.status_code == 400

        version = SnapshotBulletin(tmp_path).snapshot_dir(VersionRef(model_id, 7))
        (version / "adapter_model.safetensors").write_bytes(b"short")
        damaged = await client.get(
            f"{checkpoint}/external_weights/final/external_weights_urls"
        )
        assert damaged.status_code == 404

    asyncio.run(run())


@pytest.mark.parametrize(
    ("spec", "body", "message"),
    [
        (
            {"base_model": BASE_MODEL, "lora_config": {"rank": 8}},
            {"age_encryption_recipients": ["age1example"]},
            "age_encryption_recipients",
        ),
        (
            {"base_model": BASE_MODEL, "parameterization": "full"},
            {},
            "LoRA models only",
        ),
    ],
)
def test_rejected_save_weights_external_does_not_stall_model(
    tmp_path: Path, spec: dict, body: dict, message: str
) -> None:
    async def run() -> None:
        client, model_id = await serve(tmp_path, spec)
        response = await client.post(
            "/api/v1/save_weights_external",
            json={"model_id": model_id, "seq_id": 1, "path": "final", **body},
        )
        assert response.status_code == 400
        assert message in response.json()["message"]
        submitted = await client.post(
            "/api/v1/optim_step",
            json={"model_id": model_id, "seq_id": 2, "adam_params": {}},
        )
        resolved = await client.post(
            "/api/v1/retrieve_future",
            json={"request_id": submitted.json()["request_id"]},
        )
        assert "metrics" in resolved.json()

    asyncio.run(run())
