"""CPU export workers and the public, token-scoped archive download endpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import modal
from fastapi import FastAPI

from spindle.checkpoint_archives import (
    EXPORT_TIMEOUT_S,
    ArchiveSource,
    adapter_shapes,
    materialize_archive,
)
from spindle.control_plane.archive_download import ARCHIVE_ROUTE, archive_download_app
from spindle.control_plane.service import path_component
from spindle.deployments import DeploymentConfig
from spindle.encoding import fingerprint
from spindle.inference.bulletin import PARAMETRIZATION_FILE
from spindle.providers.modal.checkpoint_storage import CHECKPOINT_ROOT
from spindle.providers.modal.image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from spindle.providers.modal.kv import deployment_kv, shared_kv
from spindle.providers.modal.miles_v020_image import MILES_REPOSITORY
from spindle.providers.modal.sampler_storage import BULLETIN_ROOT

ASSETS = Path("/assets")
MILES_CONVERTER = Path("/root/miles/tools/convert_lora_adapter_to_peft.py")
MILES_CONVERTER_COMMIT = "2d7c1a8c2923120a6e55f412db9213e0cbf7d8ce"
converter_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        *CORE_PACKAGES,
        STITCH_PACKAGE,
        TINKER_PACKAGE,
        "transformers==5.15.1",
        "safetensors",
    )
    .env({"PYTHONPATH": "/root/miles"})
    .run_commands(
        "git init /root/miles"
        f" && git -C /root/miles fetch --depth=1 {MILES_REPOSITORY} {MILES_CONVERTER_COMMIT}"
        " && git -C /root/miles checkout --detach FETCH_HEAD",
        f"python {MILES_CONVERTER} --help",
    )
    .add_local_python_source("spindle", ignore=ignore_config_source)
)


def _hf_config(*models: str | None) -> Path | None:
    for model in models:
        if model:
            path = (ASSETS / model / "config.json").resolve()
            if path.is_relative_to(ASSETS) and path.is_file():
                return path
    return None


def _convert(
    directory: Path, destination: Path, *, source: ArchiveSource, asset_path: str | None
) -> None:
    metadata = json.loads(
        (
            directory / ("snapshot.json" if source.sampler else "metadata.json")
        ).read_bytes()
    )
    adapter = (
        directory
        if (directory / "adapter_config.json").is_file()
        else directory / "miles"
    )
    sidecar = adapter / PARAMETRIZATION_FILE
    fields = json.loads(sidecar.read_bytes()) if sidecar.is_file() else {}
    config_file = adapter / "adapter_config.json"
    config = json.loads(config_file.read_bytes()) if config_file.is_file() else {}
    hf_config = _hf_config(
        fields.get("base_model"),
        metadata.get("asset_path"),
        metadata.get("base_model"),
        source.base_model,
        config.get("base_model_name_or_path"),
        asset_path,
    )
    dropout = config.get("lora_dropout", metadata.get("lora_dropout"))
    if (
        (hf_config is None or dropout is None)
        and asset_path is None
        and source.definition_id
    ):
        row = deployment_kv().read(
            path_component(source.definition_id, "definition_id")
        )
        if row is not None:
            definition = DeploymentConfig.from_registry(row)
            hf_config = hf_config or _hf_config(definition.asset_path)
            if dropout is None:
                dropout = definition.trainer_settings.get("miles", {}).get(
                    "lora_dropout"
                )
    if hf_config is None:
        raise ValueError("Base model config.json is missing from the assets volume")

    args = [
        sys.executable,
        str(MILES_CONVERTER),
        str(adapter.relative_to(directory)),
        str(destination.relative_to(directory)),
        "--hf-config",
        str(hf_config),
        "--lora-dropout",
        str(dropout or 0.0),
    ]
    if adapter == directory and not sidecar.is_file():
        # Sampler target_modules already name the expanded HF modules, including fused projections.
        reconstructed = {
            "format_version": 1,
            "base_model": str(hf_config.parent),
            "lora_rank": config["r"],
            "lora_alpha": config["lora_alpha"],
            "lora_type": "lora",
            "target_modules": config["target_modules"],
            "experts_shared_outer_loras": any(
                ".experts." in name and len(shape) == 3 and shape[0] == 1
                for name, shape in adapter_shapes(adapter).items()
            ),
        }
        external = destination.parent / PARAMETRIZATION_FILE
        external.write_text(json.dumps(reconstructed))
        args.extend(("--adapter-parametrization", str(external.relative_to(directory))))
    subprocess.run(args, cwd=directory, check=True)


def register_export_worker(
    app: modal.App,
    volumes: dict[str, modal.Volume],
    *,
    asset_path: str | None = None,
) -> modal.Function:
    @app.function(
        name="export_checkpoint_archive",
        image=converter_image,
        serialized=True,
        volumes={**volumes},
        max_containers=1,
        timeout=EXPORT_TIMEOUT_S,
    )
    def export(source: ArchiveSource) -> str:
        volume = volumes[BULLETIN_ROOT if source.sampler else CHECKPOINT_ROOT]
        volume.reload()
        volumes["/assets"].reload()
        convert = partial(_convert, source=source, asset_path=asset_path)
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
