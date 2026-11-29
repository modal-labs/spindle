"""CPU export workers and the public, token-scoped archive download endpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import modal
from fastapi import FastAPI

from spindle.checkpoint_archives import (
    EXPORT_TIMEOUT_S,
    ArchiveSource,
    materialize_archive,
)
from spindle.control_plane.archive_download import ARCHIVE_ROUTE, archive_download_app
from spindle.encoding import fingerprint
from spindle.providers.modal.checkpoint_storage import CHECKPOINT_ROOT
from spindle.providers.modal.kv import shared_kv
from spindle.providers.modal.sampler_storage import BULLETIN_ROOT

MILES_CONVERTER = Path("/root/miles/tools/convert_lora_adapter_to_peft.py")


def register_export_worker(
    app: modal.App,
    image: modal.Image,
    volumes: dict[str, modal.Volume],
    *,
    hf_config: Path | None = None,
    dropout: float = 0.0,
) -> modal.Function:
    def convert(source: Path, destination: Path) -> None:
        if hf_config is None or not MILES_CONVERTER.is_file():
            raise ValueError("This trainer image has no Miles PEFT converter")
        metadata = json.loads((source / "metadata.json").read_bytes())
        subprocess.run(
            [
                sys.executable,
                str(MILES_CONVERTER),
                "miles",
                str(destination.relative_to(source)),
                "--hf-config",
                str(hf_config),
                "--lora-dropout",
                str(metadata.get("lora_dropout", dropout)),
            ],
            cwd=source,
            check=True,
        )

    @app.function(
        name="export_checkpoint_archive",
        image=image,
        serialized=True,
        volumes={**volumes},
        max_containers=1,
        timeout=EXPORT_TIMEOUT_S,
    )
    def export(source: ArchiveSource) -> str:
        volume = volumes[BULLETIN_ROOT if source.sampler else CHECKPOINT_ROOT]
        volume.reload()
        if hf_config is not None:
            volumes["/assets"].reload()
        path = materialize_archive(source, convert=convert, serialized=True)
        volume.commit()
        return str(path)

    return export


def register_download_endpoint(
    app: modal.App,
    image: modal.Image,
    volumes: dict[str, modal.Volume],
) -> modal.Function:
    @app.function(
        name="checkpoint_archives",
        image=image,
        serialized=True,
        volumes={**volumes},
        timeout=3600,
    )
    @modal.asgi_app(requires_proxy_auth=False)
    def downloads() -> FastAPI:
        async def reload(path: Path) -> None:
            root = (
                BULLETIN_ROOT if path.is_relative_to(BULLETIN_ROOT) else CHECKPOINT_ROOT
            )
            await volumes[root].reload.aio()

        public = FastAPI(openapi_url=None)
        public.mount(ARCHIVE_ROUTE, archive_download_app(shared_kv, reload=reload))
        return public

    return downloads


async def export_with(worker: modal.Function, source: ArchiveSource) -> Path:
    # An SDK retry may land on a different frontend while the same export is running.
    store = shared_kv()
    key = "checkpoint_archive:" + fingerprint("pending-export", asdict(source))
    pending = await store.get(key)
    if isinstance(pending, str):
        call = modal.FunctionCall.from_id(pending)
    else:
        call = await worker.spawn.aio(source)
    try:
        path = await call.get.aio(timeout=45)
    except TimeoutError:
        await store.put_if_absent(key, call.object_id)
        raise
    except (modal.exception.OutputExpiredError, modal.exception.NotFoundError):
        if pending is None:
            raise
        await store.delete(key)
        raise TimeoutError("Retry checkpoint export") from None
    except Exception:
        if pending is not None:
            await store.delete(key)
        raise
    if pending is not None:
        await store.delete(key)
    return Path(path)
