"""CPU export workers and the public, token-scoped archive download endpoint."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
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
from spindle.providers.contracts import KeyValueStore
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
MILES_CONVERTER_COMMIT = "b199dae3e8c7dbe309e65a3012fe39e1119cde76"
EXPORT_CPU = 8.0
EXPORT_MEMORY_MIB = 32_768
EXPORT_EPHEMERAL_DISK_MIB = 524_288
EXPORT_MAX_CONTAINERS = 8
EXPORT_WAIT_S = 45.0
EXPORT_CLAIM_S = 30.0
EXPORT_POLL_S = 0.05

converter_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        *CORE_PACKAGES,
        STITCH_PACKAGE,
        TINKER_PACKAGE,
        "transformers==5.15.1",
        "safetensors>=0.8.0",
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


@dataclass(frozen=True)
class _ConversionPlan:
    adapter: Path
    sidecar_exists: bool
    config: dict[str, object]
    hf_config: Path
    hf_config_sha256: str
    lora_dropout: float
    base_model_name_or_path: str | None
    revision: str | None

    def cache_key(self) -> dict[str, object]:
        return {
            "converter_commit": MILES_CONVERTER_COMMIT,
            "hf_config_sha256": self.hf_config_sha256,
            "lora_dropout": self.lora_dropout,
            "base_model_name_or_path": self.base_model_name_or_path,
            "revision": self.revision,
        }


def _hf_config(*models: object) -> Path | None:
    for model in models:
        if isinstance(model, str) and model:
            path = (ASSETS / model / "config.json").resolve()
            if path.is_relative_to(ASSETS.resolve()) and path.is_file():
                return path
    return None


def _manifest_commit(model_dir: Path) -> str | None:
    manifest_path = model_dir / ".weights-manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return None
    try:
        manifest = json.loads(manifest_path.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    commit = manifest.get("commit")
    return commit if isinstance(commit, str) and commit.strip() else None


def _first_string(*values: object) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _resolve_base_model(*values: object) -> str | None:
    for value in values:
        if (
            isinstance(value, str)
            and value.strip()
            and not value.strip().startswith("/")
        ):
            return value.strip()
    return _first_string(*values)


def _plan_conversion(
    directory: Path,
    *,
    source: ArchiveSource,
    asset_path: str | None,
    default_base_model: str | None = None,
    default_revision: str | None = None,
) -> _ConversionPlan:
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
    sidecar_exists = sidecar.is_file()
    fields = json.loads(sidecar.read_bytes()) if sidecar_exists else {}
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
    lora_config = metadata.get("lora_config")
    dropout: object = config.get("lora_dropout")
    if dropout is None:
        dropout = metadata.get("lora_dropout")
    if dropout is None and isinstance(lora_config, dict):
        dropout = lora_config.get("lora_dropout")
    if dropout is None:
        dropout = fields.get("lora_dropout")

    definition: DeploymentConfig | None = None
    if asset_path is None and source.definition_id:
        needs_definition = (
            hf_config is None
            or dropout is None
            or _first_string(
                metadata.get("base_revision"),
                metadata.get("weights_revision"),
                config.get("revision"),
                default_revision,
            )
            is None
            or _resolve_base_model(
                source.base_model,
                metadata.get("base_model"),
                default_base_model,
                config.get("base_model_name_or_path"),
                fields.get("base_model"),
            )
            is None
        )
        if needs_definition:
            row = deployment_kv().read(
                path_component(source.definition_id, "definition_id")
            )
            if row is not None:
                definition = DeploymentConfig.from_registry(row)
                hf_config = hf_config or _hf_config(definition.asset_path)
                if dropout is None:
                    miles_settings = definition.trainer_settings.get("miles")
                    if isinstance(miles_settings, dict):
                        dropout = miles_settings.get("lora_dropout", 0.0)

    if hf_config is None:
        raise ValueError("Base model config.json is missing from the assets volume")
    if dropout is None:
        raise ValueError(
            "This checkpoint does not record lora_dropout and its deployment config "
            "is no longer registered; save a sampler checkpoint or re-save on a "
            "current trainer to export portable PEFT weights."
        )
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(dropout)
        or dropout < 0
        or dropout >= 1
    ):
        raise ValueError(f"Invalid lora_dropout in checkpoint metadata: {dropout!r}")

    base_model_name_or_path = _resolve_base_model(
        source.base_model,
        metadata.get("base_model"),
        definition.weights_repo if definition is not None else None,
        default_base_model,
        config.get("base_model_name_or_path"),
        fields.get("base_model"),
    )
    revision = _first_string(
        metadata.get("base_revision"),
        metadata.get("weights_revision"),
        config.get("revision"),
        definition.recipe.weights_revision if definition is not None else None,
        default_revision,
        _manifest_commit(hf_config.parent),
    )
    return _ConversionPlan(
        adapter=adapter,
        sidecar_exists=sidecar_exists,
        config=config,
        hf_config=hf_config,
        hf_config_sha256=hashlib.sha256(hf_config.read_bytes()).hexdigest(),
        lora_dropout=float(dropout),
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
    )


def _convert_with_plan(
    directory: Path, destination: Path, *, plan: _ConversionPlan
) -> None:
    args = [
        sys.executable,
        str(MILES_CONVERTER),
        str(plan.adapter.relative_to(directory)),
        str(destination),
        "--hf-config",
        str(plan.hf_config),
        "--lora-dropout",
        str(plan.lora_dropout),
    ]
    if plan.base_model_name_or_path:
        args.extend(("--base-model-name-or-path", plan.base_model_name_or_path))
    if plan.revision:
        args.extend(("--revision", plan.revision))
    if plan.adapter == directory and not plan.sidecar_exists:
        # Sampler target_modules already name the expanded HF modules, including fused projections.
        reconstructed = {
            "format_version": 1,
            "base_model": str(plan.hf_config.parent),
            "lora_rank": plan.config["r"],
            "lora_alpha": plan.config["lora_alpha"],
            "lora_type": "lora",
            "target_modules": plan.config["target_modules"],
            "experts_shared_outer_loras": any(
                ".experts." in name and len(shape) == 3 and shape[0] == 1
                for name, shape in adapter_shapes(plan.adapter).items()
            ),
        }
        external = destination.parent / PARAMETRIZATION_FILE
        external.write_text(json.dumps(reconstructed))
        args.extend(("--adapter-parametrization", str(external)))
    subprocess.run(args, cwd=directory, check=True)


def _convert(
    directory: Path,
    destination: Path,
    *,
    source: ArchiveSource,
    asset_path: str | None,
    default_base_model: str | None = None,
    default_revision: str | None = None,
) -> None:
    plan = _plan_conversion(
        directory,
        source=source,
        asset_path=asset_path,
        default_base_model=default_base_model,
        default_revision=default_revision,
    )
    _convert_with_plan(directory, destination, plan=plan)


def register_export_worker(
    app: modal.App,
    volumes: dict[str, modal.Volume],
    *,
    asset_path: str | None = None,
    base_model: str | None = None,
    revision: str | None = None,
) -> modal.Function:
    @app.function(
        name="export_checkpoint_archive",
        image=converter_image,
        serialized=True,
        volumes={**volumes},
        cpu=EXPORT_CPU,
        memory=EXPORT_MEMORY_MIB,
        ephemeral_disk=EXPORT_EPHEMERAL_DISK_MIB,
        max_containers=EXPORT_MAX_CONTAINERS,
        timeout=EXPORT_TIMEOUT_S,
    )
    def export(source: ArchiveSource) -> str:
        volume = volumes[BULLETIN_ROOT if source.sampler else CHECKPOINT_ROOT]
        volume.reload()
        volumes["/assets"].reload()
        cached_plan: list[_ConversionPlan] = []

        def conversion_key(pinned: Path) -> dict[str, object]:
            plan = _plan_conversion(
                pinned,
                source=source,
                asset_path=asset_path,
                default_base_model=base_model,
                default_revision=revision,
            )
            cached_plan.clear()
            cached_plan.append(plan)
            return plan.cache_key()

        def convert(pinned: Path, destination: Path) -> None:
            plan = (
                cached_plan[0]
                if cached_plan
                else _plan_conversion(
                    pinned,
                    source=source,
                    asset_path=asset_path,
                    default_base_model=base_model,
                    default_revision=revision,
                )
            )
            _convert_with_plan(pinned, destination, plan=plan)

        path = materialize_archive(
            source,
            convert=convert,
            conversion_key=conversion_key,
            serialized=True,
            before_publish=volume.reload,
        )
        volume.commit()
        return str(path)

    return export


def register_download_endpoint(
    app: modal.App,
    image: modal.Image,
    volumes: dict[str, modal.Volume],
    *,
    allowed_roots: (
        Sequence[str | Path] | Callable[[], Sequence[str | Path]] | None
    ) = None,
) -> modal.Function:
    roots = tuple(volumes) if allowed_roots is None else allowed_roots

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
        public.mount(
            ARCHIVE_ROUTE,
            archive_download_app(shared_kv, reload=reload, allowed_roots=roots),
        )
        return public

    return downloads


async def _delete_if_matching(
    store: KeyValueStore, key: str, claim: str | None
) -> None:
    current = await store.get(key)
    if claim is None:
        if isinstance(current, str):
            await store.delete(key)
        return
    if isinstance(current, dict) and current.get("claim") == claim:
        await store.delete(key)


async def export_with(
    worker: modal.Function,
    source: ArchiveSource,
    *,
    clock: Callable[[], float] = time.monotonic,
    wait_timeout: float = EXPORT_WAIT_S,
) -> Path:
    # An SDK retry may land on a different frontend while the same export is running.
    store = shared_kv()
    key = "checkpoint_archive:" + fingerprint("pending-export", asdict(source))
    deadline = clock() + wait_timeout
    call: modal.FunctionCall | None = None
    claim: str | None = None

    while call is None:
        token = uuid.uuid4().hex
        now = clock()
        inserted = await store.put_if_absent(key, {"claim": token, "claimed_at": now})
        if inserted.created:
            claim = token
            try:
                spawned = await worker.spawn.aio(source)
                await store.put(
                    key,
                    {
                        "claim": token,
                        "call_id": spawned.object_id,
                        "claimed_at": clock(),
                    },
                )
            except BaseException:
                await _delete_if_matching(store, key, token)
                raise
            call = spawned
            break

        record = inserted.value
        if isinstance(record, str):
            call = modal.FunctionCall.from_id(record)
            claim = None
            break
        if isinstance(record, dict):
            call_id = record.get("call_id")
            record_claim = record.get("claim")
            if isinstance(call_id, str) and call_id:
                call = modal.FunctionCall.from_id(call_id)
                claim = record_claim if isinstance(record_claim, str) else None
                break
            claimed_at = record.get("claimed_at")
            if (
                not isinstance(claimed_at, (int, float))
                or now - float(claimed_at) >= EXPORT_CLAIM_S
            ):
                if isinstance(record_claim, str):
                    await _delete_if_matching(store, key, record_claim)
                else:
                    await store.delete(key)
                continue
        else:
            await store.delete(key)
            continue

        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("Retry checkpoint export")
        await asyncio.sleep(min(EXPORT_POLL_S, remaining))

    remaining = max(0.001, deadline - clock())
    try:
        path = await call.get.aio(timeout=remaining)
    except TimeoutError:
        raise
    except (modal.exception.OutputExpiredError, modal.exception.NotFoundError):
        await _delete_if_matching(store, key, claim)
        raise TimeoutError("Retry checkpoint export") from None
    except Exception:
        await _delete_if_matching(store, key, claim)
        raise
    await _delete_if_matching(store, key, claim)
    return Path(path)
