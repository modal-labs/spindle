from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

import httpx
import modal
from huggingface_hub import snapshot_download
from stitch import ModeConflictError, StitchError

from spindle.config_validation import runs_on_gb200
from spindle.configuration import BaseConfig
from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.control_plane.usage import SessionUsageWriter
from spindle.control_plane.deployments import DeploymentRoutes, RegistryUnavailable
from spindle.control_plane.keys import model_key, placement_key, trainer_demand_key
from spindle.control_plane.queues import (
    RECENT_WINDOW_S,
    SharedSnapshot,
    prune_queue_events,
)
from spindle.control_plane.records import ModelRecord
from spindle.deployments import DeploymentConfig
from spindle.errors import RequestRejected
from spindle.inference.capture import capture_errors
from spindle.inference.sampling import keepalive_transport, openai_task, sample_task
from spindle.providers.contracts import (
    Parameterization,
    SamplingTask,
)
from spindle.startup_timing import StartupTimeline
from spindle.telemetry.otlp import sample_trace
from spindle.usage import label_keys_from_env, meter_sample, usage_window
from spindle.version import COMMIT_ENV, deployment_tag, source_commit
from spindle.weight_sync.modal_flash import ModalFlashPool

from .app_tags import app_tags
from .capture_store import ModalDictCaptureStore, model_route_dimensions
from .checkpoint_storage import (
    CHECKPOINT_ROOT,
    ModalCheckpointStorage,
)
from .deployment import image_builder_env, trainer_deployment_env
from .deployment_apps import (
    assets_are_read_only,
    assets_volume,
)
from .deployment_configs import (
    FRONTEND_SETTINGS_ENV,
    WORKER_CONFIG_ENV,
    WORKER_ROLE_ENV,
    frontend_settings_from_env,
)
from .engines import EngineInstanceRecord, ModalEnginePlatform
from .fft_pool import (
    FFTPoolSpec,
    deploy_pool,
    pool_gateway,
    proxy_auth_headers,
    stop_pool,
)
from .image_dependencies import (
    CORE_PACKAGES,
    STITCH_PACKAGE,
    TINKER_PACKAGE,
    ignore_config_source,
)
from .kv import (
    ModalSessionKeyValueStores,
    current_app_id,
    deployment_kv,
    fft_pool_kv,
    shared_kv,
)
from .capacity import gpu_label, gpu_wait
from .lora_pool import (
    LoraPoolSpec,
)
from .lora_pool import (
    ensure_pool as ensure_lora_pool_app,
)
from .lora_pool import (
    pool_gateway as lora_pool_gateway,
)
from .lora_pool import (
    stop_pool as stop_lora_pool,
)
from .sampling import ModalSamplingTaskPlatform, call_key, rejected_sample
from .sampler_storage import BULLETIN_ROOT, ModalSamplerStorage
from .usage import USAGE_ROOT, sample_meter, usage_sink, usage_volume
from .router_image import with_router
from .stitch_control import (
    pool_key,
    publish_snapshot_async,
    start_run,
    withdraw_stale,
)
from .trainer_reconciler import (
    TRANSIENT_POLL_ERRORS,
    complete_reconcile,
    pending_reconciliations,
    reconcile_trainers,
    release_reconcile_call,
    request_reconcile,
)


SETTINGS = frontend_settings_from_env()
PLATFORM = SETTINGS.platform
DEPLOYMENTS = DeploymentRoutes(lambda: deployment_kv(), lambda: shared_kv())
APP_NAME = PLATFORM["frontend"]
# Placement for the CPU-only frontend; trainers and samplers keep their own
# (unpinned by default) placement.
FRONTEND_REGION = PLATFORM["modal"]["region"] or "us-east"
MODEL_ASSET_ROOT = "/assets"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")
# Trainer state that shares the weight suffixes.
NON_WEIGHT_FILES = {
    "optimizer.bin",
    "optimizer.pt",
    "scaler.pt",
    "scheduler.pt",
    "training_args.bin",
}
SHARD_NAME = re.compile(r"(.+)-\d+-of-(\d+)(\.\w+)")
SESSION_IDLE_TIMEOUT = SETTINGS.session_idle_timeout_s
FFT_POOL_IDLE_TIMEOUT = LORA_POOL_IDLE_TIMEOUT = SETTINGS.pool_idle_timeout_s
FFT_POOL_TOUCH_INTERVAL = 60.0
LORA_POOL_CHECK_INTERVAL = 60.0
SWEEP_PERIOD = modal.Period(seconds=SETTINGS.sweep_interval_s)
CHECKPOINT_READ_LOCK = asyncio.Lock()
_pool_touches: dict[str, float] = {}
_lora_pool_gateways: dict[str, tuple[float, str]] = {}
_lora_pool_checks: dict[str, asyncio.Lock] = {}
_adapter_publishes: dict[str, asyncio.Task[None]] = {}
_published_versions = WeakValueDictionary[str, SharedSnapshot[int | None]]()
_weights_ready: set[str] = set()
_route_dimensions: dict[str, tuple[int | None, int | None]] = {}
_weights_starts: dict[str, asyncio.Lock] = {}
_routers = {}
CHECKPOINT_VOLUME_NAME = PLATFORM["storage"]["checkpoints"]
checkpoint_volume = modal.Volume.from_name(
    CHECKPOINT_VOLUME_NAME, create_if_missing=True, version=2
)
sampler_volume = modal.Volume.from_name(
    PLATFORM["storage"]["bulletin"], create_if_missing=True, version=2
)
sampler_storage = ModalSamplerStorage(sampler_volume)
TRAINER_DEPLOYMENT_ENV = {
    **trainer_deployment_env(),
    **image_builder_env(),
    FRONTEND_SETTINGS_ENV: json.dumps(asdict(SETTINGS)),
    "SPINDLE_APP_NAME": APP_NAME,
    COMMIT_ENV: source_commit() or "",
}
app = modal.App(APP_NAME, tags=app_tags("frontend"))


async def _read_checkpoint_metadata(uri: str) -> dict[str, object]:
    return await ModalCheckpointStorage(
        checkpoint_volume, CHECKPOINT_ROOT, lock=CHECKPOINT_READ_LOCK
    ).read_metadata(uri)


async def _list_checkpoints(model_id: str | None) -> list[dict[str, object]]:
    return await ModalCheckpointStorage(
        checkpoint_volume, CHECKPOINT_ROOT, lock=CHECKPOINT_READ_LOCK
    ).list(model_id)


async def _delete_checkpoint(uri: str) -> None:
    await ModalCheckpointStorage(
        checkpoint_volume, CHECKPOINT_ROOT, lock=CHECKPOINT_READ_LOCK
    ).delete(uri)


base_image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .pip_install(*CORE_PACKAGES, TINKER_PACKAGE)
    .pip_install(STITCH_PACKAGE, "huggingface-hub")
)


def _frontend_image(base):
    return base.env(TRAINER_DEPLOYMENT_ENV).add_local_python_source(
        "spindle", ignore=ignore_config_source
    )


image = _frontend_image(base_image)
sample_image = _frontend_image(with_router(base_image))


@app.function(image=image)
def deployed_platform():
    return PLATFORM


@app.function(image=image)
async def deployed_pools():
    return [
        value
        for registry, prefix in (
            (shared_kv(), "lora_pool:"),
            (fft_pool_kv(), "fft_pool:"),
        )
        for _, value in await registry.list_items(prefix)
    ]


model_assets = assets_volume(PLATFORM)
ASSETS_READ_ONLY = assets_are_read_only(PLATFORM)
API_SECRET_NAME = PLATFORM["secrets"]["api"]
HF_SECRET_NAME = PLATFORM["secrets"]["huggingface"]
proxy_secret = modal.Secret.from_name(
    PLATFORM["secrets"]["sampler_proxy"],
    required_keys=["MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"],
)


def _indexed_shards(index: Path) -> set[str]:
    try:
        shards = set(
            json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid weight index: {index}") from exc
    if not shards:
        raise ValueError(f"weight index lists no files: {index}")
    return shards


def _verify_weight_files(checkpoint: str) -> None:
    """Raise unless a pre-staged checkpoint directory holds all of its weight files."""
    root = Path(checkpoint)
    names = {path.name for path in root.glob("*") if path.is_file()}
    indexes = sorted(name for name in names if name.endswith(".index.json"))
    for index in indexes:
        missing = sorted(
            shard
            for shard in _indexed_shards(root / index)
            if not (root / shard).is_file()
        )
        if missing:
            raise FileNotFoundError(
                "pre-staged model assets incomplete on read-only volume: "
                f"{checkpoint} is missing {', '.join(missing)}, listed in {index}"
            )
    if indexes:
        return
    weights = {name for name in names if name.endswith(WEIGHT_SUFFIXES)}
    weights -= NON_WEIGHT_FILES
    if not weights:
        raise FileNotFoundError(
            "pre-staged model assets missing on read-only volume: "
            f"{checkpoint} has no weight files"
        )
    shards = Counter(
        match.groups() for name in weights if (match := SHARD_NAME.fullmatch(name))
    )
    for (prefix, total, suffix), count in shards.items():
        if count < int(total):
            raise FileNotFoundError(
                "pre-staged model assets incomplete on read-only volume: "
                f"{checkpoint} has {count} of {total} {prefix}*{suffix} shards"
            )


@app.function(
    image=image,
    volumes={MODEL_ASSET_ROOT: model_assets},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)] if HF_SECRET_NAME else [],
    timeout=4 * 60 * 60,
    max_containers=4,
    retries=2,
)
async def prepare_model_assets(definition_id: str) -> None:
    definition = await module_for(definition_id, check=True)
    started = time.time()
    assets = [
        (
            definition.weights_repo,
            definition.recipe.weights_revision,
            definition.asset_path,
        ),
    ]
    if definition.recipe.inference_draft_model:
        assets.append(
            (
                definition.recipe.inference_draft_model,
                definition.recipe.inference_draft_model_revision,
                definition.draft_asset_path,
            )
        )
    if ASSETS_READ_ONLY:
        await model_assets.reload.aio()
    for repo_id, revision, checkpoint in assets:
        checkpoint = os.path.normpath(checkpoint)  # noqa: ASYNC240 - lexical normalization, no I/O
        if (
            os.path.commonpath((MODEL_ASSET_ROOT, checkpoint)) != MODEL_ASSET_ROOT
            or checkpoint == MODEL_ASSET_ROOT
        ):
            raise ValueError(f"invalid model asset path: {checkpoint}")
        if ASSETS_READ_ONLY:
            await asyncio.to_thread(_verify_weight_files, checkpoint)
            continue
        await asyncio.to_thread(
            snapshot_download,
            repo_id=repo_id,
            revision=revision or None,
            local_dir=checkpoint,
        )
    if not ASSETS_READ_ONLY:
        await model_assets.commit.aio()
    StartupTimeline(
        "model-assets", origin=started, labels={"path": definition.asset_path}
    ).mark("assets_ready")
    weights = _weights_of(definition)
    await shared_kv().put(f"model_assets_ready:{weights}", time.time())
    for target in await DEPLOYMENTS.definitions():
        if _weights_of(target) != weights:
            continue
        try:
            await kick_trainer_reconciler(target.definition_id)
        except Exception:
            logging.getLogger(__name__).exception(
                "kick trainer reconciler after assets ready %s", target.definition_id
            )


@app.function(image=image)
async def start_weights_download(definition_id: str) -> bool:
    """Start the base-weight download for `spindle deploy`; True while it runs."""
    await module_for(definition_id, check=True)
    downloading = await _start_weights_download(definition_id) is not None
    try:
        await kick_trainer_reconciler(definition_id)
    except Exception:
        logging.getLogger(__name__).exception(
            "kick trainer reconciler after deploy %s", definition_id
        )
    return downloading


async def _touch_fft_pool(spec: FFTPoolSpec) -> None:
    if spec.latest:
        return
    now = time.time()
    if now - _pool_touches.get(spec.app_name, 0.0) < FFT_POOL_TOUCH_INTERVAL:
        return
    _pool_touches[spec.app_name] = now
    await fft_pool_kv().put(_touch_key(spec), {"touched_at": now})


def _touch_key(spec: FFTPoolSpec) -> str:
    return f"fft_pool_touch:{spec.app_name}"


async def _last_touched(registry, spec: FFTPoolSpec, record: dict) -> float:
    touch = await registry.get(_touch_key(spec))
    return max(
        float(record["touched_at"]),
        float(touch["touched_at"]) if touch is not None else 0.0,
    )


@app.function(image=image, max_containers=1, timeout=20 * 60, retries=2)
async def ensure_fft_pool(spec: dict) -> str:
    pool = FFTPoolSpec.from_dict(spec)
    gateway = await asyncio.to_thread(deploy_pool, pool)
    await fft_pool_kv().put(
        f"fft_pool:{pool.app_name}",
        {**pool.as_dict(), "touched_at": time.time()},
    )
    return gateway


@app.function(
    image=image,
    max_containers=1,
    timeout=20 * 60,
    retries=2,
    secrets=[proxy_secret],
)
async def ensure_lora_pool(spec: dict, idle_record: dict | None = None) -> str | None:
    """Deploy the pool, or stop it if it is still the idle one in `idle_record`.

    One function does both because it runs one call at a time.
    """
    if idle_record is not None:
        await _stop_idle_lora_pool(idle_record)
        return None
    # Trainers do not know which kind of pool this frontend's registry asks for.
    pool = await _lora_pool(str(spec["definition_id"]))
    gateway = await asyncio.to_thread(ensure_lora_pool_app, pool)
    run = await asyncio.to_thread(start_run, pool) if pool.stitch else {}
    await shared_kv().put(
        pool_key(pool), {**pool.as_dict(), **run, "touched_at": time.time()}
    )
    return gateway


async def _stop_idle_lora_pool(record: dict) -> None:
    pool = LoraPoolSpec.from_dict(record)
    registry = shared_kv()
    # A retry of an interrupted stop finds no record.
    if await registry.get(pool_key(pool)) not in (None, record):
        return
    if not await _lora_pool_is_idle(pool, record):
        return
    await registry.delete(pool_key(pool))
    # Samplers touch the pool, then read its record. Any that read it before the
    # delete show up here; the rest wait for this call and then deploy a new pool.
    if not await _lora_pool_is_idle(pool, record):
        await registry.put_if_absent(pool_key(pool), record)
        return
    try:
        await asyncio.to_thread(stop_lora_pool, pool)
    except Exception:
        await registry.put_if_absent(pool_key(pool), record)
        raise
    await registry.delete(_lora_touch_key(pool))
    _lora_pool_gateways.pop(pool.app_name, None)


async def _lora_pool_is_idle(pool: LoraPoolSpec, record: dict) -> bool:
    touch = await shared_kv().get(_lora_touch_key(pool)) or {}
    touched_at = max(float(value.get("touched_at", 0.0)) for value in (record, touch))
    # Samplers may use a pool for a whole check interval after they touch it.
    idle_after = max(LORA_POOL_IDLE_TIMEOUT, LORA_POOL_CHECK_INTERVAL)
    return touched_at <= time.time() - idle_after


async def _lora_pool(definition_id: str) -> LoraPoolSpec:
    return LoraPoolSpec.of(await module_for(definition_id), APP_NAME)


def _lora_touch_key(pool: LoraPoolSpec) -> str:
    return f"lora_pool_touch:{pool.app_name}"


class WeightsDownloadFailed(ValueError):
    pass


def _assets_scope() -> str:
    """The volume that holds the weights, or "" for the default writable one."""
    storage = PLATFORM["storage"]
    environment = storage.get("assets_environment") or ""
    default = BaseConfig.platform["storage"]["assets"]  # ty: ignore[invalid-argument-type]
    if ASSETS_READ_ONLY or environment or storage["assets"] != default:
        return f"|vol:{environment}/{storage['assets']}"
    return ""


def _weights_of(definition) -> str:
    draft = definition.draft_asset_path
    draft_revision = definition.recipe.inference_draft_model_revision
    suffix = f"|draft:{draft}@{draft_revision}" if draft else ""
    revision = definition.recipe.weights_revision
    return f"{definition.asset_path}@{revision}{suffix}{_assets_scope()}"


async def _weights_id(definition_id: str) -> str:
    return _weights_of(await module_for(definition_id))


async def _weights_ready_key(definition_id: str) -> str:
    return f"model_assets_ready:{await _weights_id(definition_id)}"


async def _weights_call_key(definition_id: str) -> str:
    definition = await module_for(definition_id)
    # Different drafters still share the target directory. Join its active
    # download, then let the readiness check start any missing draft download.
    return f"model_assets_call:{definition.asset_path}"


async def _legacy_weights_ready(store, weights: str) -> bool:
    # Legacy keys don't say which volume holds the weights.
    if _assets_scope():
        return False
    for d in await DEPLOYMENTS.definitions():
        revision = d.recipe.weights_revision
        key = f"model_assets_ready:{d.definition_id}:{d.weights_repo}@{revision}"
        if _weights_of(d) == weights and await store.get(key) is not None:
            return True
    return False


async def _weights_are_ready(definition_id: str) -> bool:
    weights = await _weights_id(definition_id)
    if weights in _weights_ready:
        return True
    store = shared_kv()
    key = await _weights_ready_key(definition_id)
    if await store.get(key) is None:
        if not await _legacy_weights_ready(store, weights):
            return False
        await store.put(key, time.time())
    _weights_ready.add(weights)
    return True


async def _call_running(call_id: str) -> bool:
    """Whether a spawned call is still running; raises its error if it failed."""
    try:
        await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
    except modal.exception.OutputExpiredError:
        return False
    except (TimeoutError, modal.exception.TimeoutError):
        return True
    except TRANSIENT_POLL_ERRORS:
        logging.getLogger(__name__).exception("weights download poll %s", call_id)
        return True
    return False


async def _weights_download(definition_id: str) -> float | None:
    """When the running base-weight download started, or None if none is running."""
    if await _weights_are_ready(definition_id):
        return None
    record = await shared_kv().get(await _weights_call_key(definition_id))
    if record is None:
        return None
    if record["weights"] != await _weights_id(definition_id):
        return await _start_weights_download(definition_id)
    try:
        running = await _call_running(record["call_id"])
    except Exception as exc:
        if await _weights_are_ready(definition_id):
            return None
        raise WeightsDownloadFailed(
            f"Downloading weights for {definition_id} failed: {exc}"
        ) from exc
    return float(record["started_at"]) if running else None


async def _start_weights_download(definition_id: str) -> float | None:
    """Join the running download, or start one unless the weights are ready."""
    lock = _weights_starts.setdefault(
        (await module_for(definition_id)).asset_path, asyncio.Lock()
    )
    async with lock:
        if await _weights_are_ready(definition_id):
            return None
        store = shared_kv()
        key = await _weights_call_key(definition_id)
        stale = await store.get(key)
        if stale is not None:
            try:
                if await _call_running(stale["call_id"]):
                    return float(stale["started_at"])
            except Exception:
                logging.getLogger(__name__).exception(
                    "restarting failed weights download %s", definition_id
                )
            if await _weights_are_ready(definition_id):
                return None
        call = await prepare_model_assets.spawn.aio(definition_id)
        record = {
            "call_id": call.object_id,
            "started_at": time.time(),
            "weights": await _weights_id(definition_id),
        }
        inserted = await store.put_if_absent(key, record)
        if not inserted.created:
            existing = inserted.value
            if stale is None or existing["call_id"] != stale["call_id"]:
                # Another API server started one first; join it instead.
                await call.cancel.aio()
                return float(existing["started_at"])
            await store.put(key, record)
        return record["started_at"]


async def _ensure_weights_ready(definition_id: str) -> None:
    """Join or start the base-weight download and wait for it to finish."""
    while await _start_weights_download(definition_id) is not None:
        record = await shared_kv().get(await _weights_call_key(definition_id))
        try:
            await modal.FunctionCall.from_id(record["call_id"]).get.aio()
        except Exception as exc:
            if await _weights_are_ready(definition_id):
                return
            if record["weights"] != await _weights_id(definition_id):
                continue
            raise WeightsDownloadFailed(
                f"Downloading weights for {definition_id} failed: {exc}"
            ) from exc


async def _trainer_booted(registry, definition_id: str) -> bool:
    return any(
        record.definition_id == definition_id
        and record.state in {"starting", "running"}
        for _, value in await registry.list_items("engine_instance:")
        for record in (EngineInstanceRecord.model_validate(value),)
    )


async def _ready_lora_pool(spec: LoraPoolSpec) -> str:
    """Refresh warm pools locally; serialize only missing-pool deployment."""
    key = spec.app_name
    cached = _lora_pool_gateways.get(key)
    if cached is not None and cached[0] > time.monotonic():
        return cached[1]
    lock = _lora_pool_checks.setdefault(key, asyncio.Lock())
    async with lock:
        cached = _lora_pool_gateways.get(key)
        if cached is not None and cached[0] > time.monotonic():
            return cached[1]
        expires_at = time.monotonic() + LORA_POOL_CHECK_INTERVAL
        # Before reading the record, so that an idle stop sees this touch. Apart from
        # the record, so a touch never restores a replaced start_id.
        await shared_kv().put(_lora_touch_key(spec), {"touched_at": time.time()})
        try:
            gateway = await lora_pool_gateway(spec)
            missing = await shared_kv().get(pool_key(spec)) is None
        except modal.exception.NotFoundError:
            missing = True
        if missing:
            # The remote function retains single concurrency, and rechecks
            # existence before deploying to avoid competing deploys.
            gateway = await ensure_lora_pool.remote.aio(spec.as_dict())
        _lora_pool_gateways[key] = (expires_at, gateway)
        return gateway


async def _stage_adapter(spec: LoraPoolSpec, identity: str) -> None:
    """Have every replica of the pool copy a version one of them was missing."""
    publish = _adapter_publishes.get(identity)
    if publish is None:
        publish = asyncio.create_task(_publish_adapter(spec, identity))
        _adapter_publishes[identity] = publish
        publish.add_done_callback(lambda _: _adapter_publishes.pop(identity))
    # Other samples may be waiting for the same version.
    await asyncio.shield(publish)


async def _publish_adapter(spec: LoraPoolSpec, identity: str) -> None:
    run = await shared_kv().get(pool_key(spec))
    try:
        if not isinstance(run, dict):
            raise ModeConflictError(f"{spec.app_name} has no record")
        await publish_snapshot_async(run, identity)
    except ModeConflictError:
        # The pool was redeployed from scratch; the sample's next attempt publishes again.
        _lora_pool_gateways.pop(spec.app_name, None)
        await ensure_lora_pool.remote.aio(spec.as_dict())
    except StitchError as error:
        logging.getLogger(__name__).warning("could not stage %s: %s", identity, error)


async def _follow_published_version(task: dict, definition: DeploymentConfig) -> dict:
    """Have a `latest` sample ask for the newest version its trainer committed.

    A replica that has not staged that version then reports it missing. It would
    otherwise keep serving an old one if the trainer could not announce the new one.
    """
    if not (definition.stitch_lora_pool and task["model_id"] and task.get("latest")):
        return task
    model_id = str(task["model_id"])
    published = _published_versions.get(model_id)
    if published is None:
        published = _published_versions[model_id] = SharedSnapshot(
            lambda _: sampler_storage.published_version(model_id),
            time.monotonic,
            max_age_s=0,
        )
    arrived_at = time.monotonic()
    read_at, version = await published.get()
    if read_at < arrived_at:
        # An in-flight read can predate a save that this sample must see.
        _, version = await published.get()
    if version is None:
        return task
    return {**task, "publish_version": max(int(task["publish_version"]), version)}


async def _check_capture_owner(task: dict) -> None:
    # Concurrent submissions can both spawn before the frontend records the winning call.
    call_id = modal.current_function_call_id()
    if call_id is None:
        return
    store = ModalSessionKeyValueStores().for_session(task["session_id"])
    key = call_key(task["request_id"])
    async with asyncio.timeout(60):
        while (owner := await store.get(key)) is None:
            await asyncio.sleep(0.1)
    if owner != call_id:
        raise RequestRejected("another rollout owns this sample")


async def _capture_dimensions(
    definition: DeploymentConfig,
) -> tuple[int | None, int | None]:
    weights = _weights_of(definition)
    if weights in _route_dimensions:
        return _route_dimensions[weights]
    path = definition.asset_path.removeprefix(f"{MODEL_ASSET_ROOT}/")
    try:
        chunks = [
            chunk async for chunk in model_assets.read_file.aio(f"{path}/config.json")
        ]
    except FileNotFoundError:
        return None, None
    dimensions = model_route_dimensions(b"".join(chunks))
    if all(dimensions):
        _route_dimensions[weights] = dimensions
    return dimensions


@app.function(
    image=sample_image,
    min_containers=0,
    buffer_containers=2,
    memory=4096,
    timeout=60 * 60,
    retries=2,
    nonpreemptible=True,
    secrets=[proxy_secret, modal.Secret.from_name(API_SECRET_NAME)],
    volumes={USAGE_ROOT: usage_volume(APP_NAME)},
)
@modal.concurrent(max_inputs=128, target_inputs=16)
async def execute_sample(task: dict) -> dict:
    stats: dict = {}
    try:
        with sample_trace(task, stats):
            plan = task.get("capture_plan")
            if plan:
                with capture_errors():
                    await _check_capture_owner(task)
            pool = await _sampler_pool(task, stats)
            task = await _follow_published_version(task, pool.definition)
            store = None
            layers = experts = None
            if plan:
                with capture_errors():
                    store = _capture_store()
                    if plan.get("routed_experts"):
                        layers, experts = await _capture_dimensions(pool.definition)
            result = await sample_task(
                task,
                pool.gateway,
                headers=proxy_auth_headers(),
                client=_pool_http_client(),
                context_length=pool.definition.max_context_length,
                stop_token_ids_only=pool.stop_token_ids_only,
                image_token_id=pool.definition.image_token_id,
                legacy_ranks=1
                if pool.definition.sampler_handles_affinity
                else pool.definition.sampler_ranks,
                capture_store=store,
                capture_num_layers=layers,
                capture_experts_per_token=experts,
                router=pool.router,
                on_wait=pool.on_wait,
                on_missing_adapter=pool.on_missing_adapter,
                stats=stats,
            )
    except RequestRejected as error:
        return rejected_sample(error)
    _meter_sample(task, stats)
    return result


@app.function(
    image=sample_image,
    min_containers=0,
    timeout=60 * 60,
    nonpreemptible=True,
    secrets=[proxy_secret, modal.Secret.from_name(API_SECRET_NAME)],
    volumes={USAGE_ROOT: usage_volume(APP_NAME)},
)
@modal.concurrent(max_inputs=128, target_inputs=16)
async def execute_openai(task: dict):
    stats: dict = {}
    with sample_trace(task, stats):
        pool = await _sampler_pool(task, stats)
        task = await _follow_published_version(task, pool.definition)
        if pool.stop_token_ids_only:
            raise ValueError("this model's sampler runs without a tokenizer")
        async for chunk in openai_task(
            task,
            pool.gateway,
            client=_pool_http_client(),
            headers=proxy_auth_headers(),
            context_length=pool.definition.max_context_length,
            accepts_images=pool.definition.image_token_id is not None,
            on_wait=pool.on_wait,
            on_missing_adapter=pool.on_missing_adapter,
            stats=stats,
        ):
            yield chunk
    _meter_sample(task, stats)


def _meter_sample(task: dict, stats: dict) -> None:
    meter = sample_meter(APP_NAME)
    if meter is None:
        return
    try:
        meter_sample(
            meter,
            app_name=stats["pool_app_name"],
            base_model=str(task["base_model"]),
            session_id=task["session_id"],
            stats=stats,
        )
    except Exception:  # noqa: BLE001 - usage must not fail a sample
        logging.getLogger(__name__).warning("usage metering failed")


_pool_client: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def _pool_http_client() -> httpx.AsyncClient:
    global _pool_client
    loop = asyncio.get_running_loop()
    if _pool_client is None or _pool_client[0] is not loop:
        _pool_client = (
            loop,
            httpx.AsyncClient(
                trust_env=False,
                transport=keepalive_transport(
                    limits=httpx.Limits(
                        max_connections=None, max_keepalive_connections=256
                    )
                ),
            ),
        )
    return _pool_client[1]


@dataclass(frozen=True)
class SamplerPool:
    definition: Any
    gateway: str
    stop_token_ids_only: bool
    on_wait: Callable[[], Awaitable[None]]
    router: Any = None
    on_missing_adapter: Callable[[str], Awaitable[None]] | None = None


async def _sampler_pool(task: dict, stats: dict) -> SamplerPool:
    definition_id = str(task["engine_definition_id"])
    parameterization = await parameterization_for(definition_id)
    if parameterization not in {"full", "lora"}:
        raise ValueError(f"unsupported sampling definition: {definition_id}")
    definition = await module_for(definition_id)
    stop_token_ids_only = bool(definition.inference_settings.get("skip_tokenizer_init"))
    if task["model_id"] is None:
        await _ensure_weights_ready(definition_id)
    if parameterization == "lora":
        spec = LoraPoolSpec.of(definition, APP_NAME)
        stats["pool_app_name"] = spec.app_name
        gateway = await _ready_lora_pool(spec)
        router = None
        if definition.recipe.inference_lora_routing == "cache_wait":
            if spec.app_name not in _routers:
                # The Rust extension exists only in the Modal image; `modal
                # deploy` imports this module locally.
                from .router import create_router

                settings = definition.inference_settings
                _routers[spec.app_name] = create_router(
                    spec,
                    gateway,
                    capacity=settings["max_running_requests"],
                    prefill_tokens_per_second=definition.recipe.inference_routing_prefill_tokens_per_second,
                    balance_absolute=definition.recipe.inference_routing_balance_absolute,
                    balance_relative=definition.recipe.inference_routing_balance_relative,
                    cache_threshold=definition.recipe.inference_routing_cache_threshold,
                )
            router = _routers[spec.app_name]

        async def keep_pool_ready() -> None:
            # Retries can outlive the cached readiness check. The pool's URL
            # is stable across redeployment of the same definition/revision.
            await _ready_lora_pool(spec)  # ty: ignore[invalid-argument-type]

        return SamplerPool(
            definition,
            gateway,
            stop_token_ids_only,
            keep_pool_ready,
            router,
            partial(_stage_adapter, spec),
        )
    spec = (
        FFTPoolSpec.base(definition_id, APP_NAME)
        if task["model_id"] is None
        else FFTPoolSpec(
            definition_id=definition_id,
            model_id=str(task["model_id"]),
            latest=bool(task.get("latest")),
            version=int(task["publish_version"]),
            frontend=APP_NAME,
        )
    )
    # ensure_pool skips the base pool while weights download; deploy it here if
    # nothing has, whether or not this call waited for the download.
    if task["model_id"] is None and (
        await fft_pool_kv().get(f"fft_pool:{spec.app_name}") is None
    ):
        await ensure_fft_pool.remote.aio(spec.as_dict())
    await _touch_fft_pool(spec)
    stats["pool_app_name"] = spec.app_name
    return SamplerPool(
        definition,
        await pool_gateway(spec),
        stop_token_ids_only,
        lambda: _touch_fft_pool(spec),
    )


def _latest_pool(model) -> FFTPoolSpec:
    return FFTPoolSpec(
        model.engine_definition_id,
        model.model_id,
        True,
        0,
        frontend=APP_NAME,
        **(model.spec.get("rollout") or {}),
    )


async def _model_record(kv, model_id: str):
    return ModelRecord.model_validate(await kv.get(model_key(model_id)))


async def module_for(definition_id: str, *, check: bool = False):
    definition = (
        await DEPLOYMENTS.get(definition_id, check=True)
        if check
        else await DEPLOYMENTS.get(definition_id)
    )
    if definition is None:
        raise KeyError(definition_id)
    return definition


async def parameterization_for(definition_id: str) -> Parameterization | None:
    definition = await DEPLOYMENTS.get(definition_id)
    return None if definition is None else definition.parameterization


def trainer_slots(definition_id: str) -> int | None:
    recipe = getattr(DEPLOYMENTS.cached(definition_id), "recipe", None)
    return None if recipe is None else recipe.trainer_max_clients_per_instance


async def _trainer_revision(definition_id: str) -> str | None:
    try:
        return (await module_for(definition_id)).trainer_revision()
    except KeyError:
        return None


@app.function(
    image=image,
    max_containers=1,
    timeout=20 * 60,
    retries=3,
)
async def trainer_reconciler(delay_seconds: float = 0.0) -> None:
    if delay_seconds > 0:
        await asyncio.sleep(delay_seconds)
    call_id = modal.current_function_call_id()

    async def run(definition_id: str, token: str) -> None:
        module = await DEPLOYMENTS.get(definition_id, check=True)
        if module is None or await deployment_error(definition_id):
            await complete_reconcile(definition_id, token)
            return
        expected_revision = module.trainer_revision()
        weights_ready = await _weights_are_ready(definition_id)
        maximum_instances = module.recipe.trainer_max_instances

        async def spawn_pinned(target_id: str, instance_id: str) -> tuple[str, str]:
            return await _spawn_engine_with_revision(
                target_id, instance_id, deployment=module
            )

        async def pinned_revision(_target_id: str) -> str:
            return expected_revision

        try:
            await reconcile_trainers(
                shared_kv(),
                ModalEnginePlatform(shared_kv(), spawn_pinned, pinned_revision),
                definition_id,
                revision=expected_revision,
                maximum_instances=maximum_instances,
                models_per_instance=module.recipe.trainer_max_clients_per_instance,
                scale_up=weights_ready,
            )
        except Exception:
            logging.getLogger(__name__).exception(
                "trainer reconcile %s",
                definition_id,
            )
            raise
        await complete_reconcile(definition_id, token)

    pending = await pending_reconciliations()
    try:
        await asyncio.gather(
            *(run(definition_id, token) for definition_id, token in pending.items())
        )
    finally:
        await release_reconcile_call(call_id)  # ty: ignore[invalid-argument-type]
    remaining = await pending_reconciliations()
    if remaining:
        await kick_trainer_reconciler(next(iter(remaining)))


async def kick_trainer_reconciler(definition_id: str) -> None:
    if await parameterization_for(definition_id) is None:
        return

    async def spawn(delay_seconds: float) -> str:
        call = await trainer_reconciler.spawn.aio(delay_seconds)
        return call.object_id

    await request_reconcile(spawn, definition_id)


async def _spawn_engine_with_revision(
    definition_id: str, instance_id: str, *, deployment=None
) -> tuple[str, str]:
    if error := await deployment_error(definition_id):
        raise ValueError(error)
    if deployment is None:
        deployment = await module_for(definition_id)
    call = await _trainer_function_for(deployment).spawn.aio(
        instance_id,
        # Trainer apps from earlier releases reject fields they do not know.
        deployment.model_dump_json(
            exclude={"sampler_handles_affinity", "stitch_lora_pool"}
        ),
        current_app_id(),
    )
    return call.object_id, deployment.trainer_revision()


async def _spawn_engine(definition_id: str, instance_id: str) -> str:
    call_id, _ = await _spawn_engine_with_revision(definition_id, instance_id)
    return call_id


def _trainer_function_for(deployment) -> modal.Function:
    return modal.Function.from_name(
        deployment.trainer_app_name,
        "trainer",
        environment_name=PLATFORM["modal"]["environment"],
    )


async def _trainer_function(definition_id: str) -> modal.Function:
    return _trainer_function_for(await module_for(definition_id))


async def _trainer_gpus(definition_id: str) -> str:
    recipe = (await module_for(definition_id)).recipe
    return gpu_label(
        recipe.trainer_gpu, recipe.trainer_gpus_per_node, recipe.trainer_nodes
    )


async def deployment_error(definition_id: str) -> str | None:
    registry = shared_kv()
    key = f"deployment_failure:{definition_id}"
    record = await registry.get(key)
    if record:
        if time.time() - record.get("failed_at", 0) >= 300:
            await registry.delete(key)
            return None
        return f"Trainer startup failed for {definition_id}: {record['error']}. See Modal call logs for instance {record['instance_id']}; automatic retries resume after five minutes, or run spindle deployment retry."
    return None


@app.function(image=image)
async def clear_deployment_failure(definition_id: str) -> None:
    await module_for(definition_id)
    await shared_kv().delete(f"deployment_failure:{definition_id}")
    await kick_trainer_reconciler(definition_id)


_pool_store: tuple[asyncio.AbstractEventLoop, ModalDictCaptureStore] | None = None


def _capture_store() -> ModalDictCaptureStore | None:
    global _pool_store
    loop = asyncio.get_running_loop()
    if _pool_store is None or _pool_store[0] is not loop:
        store = _new_capture_store()
        if store is None:
            return None
        _pool_store = loop, store
    return _pool_store[1]


def _new_capture_store() -> ModalDictCaptureStore | None:
    try:
        app_id = current_app_id()
    except RuntimeError:
        return None
    return ModalDictCaptureStore(
        app_id=app_id,
        environment_name=PLATFORM["modal"]["environment"],
    )


def _plane():
    kv = shared_kv()
    task_stores = ModalSessionKeyValueStores()
    capture_cleanup = _new_capture_store()
    engines = ModalEnginePlatform(kv, _spawn_engine_with_revision, _trainer_revision)

    async def spawn_sampling(task: SamplingTask) -> str:
        call = await execute_sample.spawn.aio(asdict(task))
        return call.object_id

    async def prepare_model(model) -> None:
        parameterization = await parameterization_for(model.engine_definition_id)
        if parameterization is None:
            return
        if await _start_weights_download(model.engine_definition_id) is not None:
            return
        if parameterization == "full":
            await ensure_fft_pool.spawn.aio(_latest_pool(model).as_dict())
        elif await _trainer_booted(kv, model.engine_definition_id):
            # Otherwise the trainer deploys the pool once it boots.
            await ensure_lora_pool.spawn.aio(
                (await _lora_pool(model.engine_definition_id)).as_dict()
            )

    async def ensure_pool(session) -> None:
        definition_id = session.engine_definition_id
        parameterization = await parameterization_for(definition_id)
        if parameterization is None:
            return
        if (
            session.model_id is None
            and await _start_weights_download(definition_id) is not None
        ):
            return
        if parameterization == "lora":
            await _ready_lora_pool(await _lora_pool(definition_id))
            return
        if session.model_id is None:
            pool = FFTPoolSpec.base(definition_id, APP_NAME)
        elif session.publish_version is None:
            return
        else:
            pool = FFTPoolSpec(
                definition_id=definition_id,
                model_id=session.model_id,
                latest=session.latest,
                version=session.publish_version,
                frontend=APP_NAME,
            )
        registry = fft_pool_kv()
        key = f"fft_pool:{pool.app_name}"
        record = await registry.get(key)
        if record is None:
            if pool.latest:
                pool = _latest_pool(await _model_record(kv, session.model_id))
            await ensure_fft_pool.remote.aio(pool.as_dict())
        else:
            await _touch_fft_pool(pool)

    async def kick_trainers(definition_id: str) -> bool:
        await kick_trainer_reconciler(definition_id)
        if await parameterization_for(definition_id) is None:
            return False
        module = await module_for(definition_id)
        maximum = module.recipe.trainer_max_instances
        expected = module.trainer_revision()
        instances = [
            instance
            for instance in await engines.list_instances()
            if instance.definition_id == definition_id and not instance.terminal
        ]
        return any(
            instance.state in {"starting", "draining"}
            or (expected is not None and instance.revision != expected)
            for instance in instances
        ) or len(instances) < int(maximum)

    return ControlPlane(
        kv,
        engines,
        sampling_tasks=ModalSamplingTaskPlatform(task_stores, spawn_sampling),
        session_idle_timeout=SESSION_IDLE_TIMEOUT,
        ensure_sampling_pool=ensure_pool,
        prepare_model=prepare_model,
        downloading_weights=_weights_download,
        creation_error=deployment_error,
        sampling_task_stores=task_stores,
        capture_store=capture_cleanup,
        read_checkpoint_metadata=_read_checkpoint_metadata,
        read_sampler_artifact=sampler_storage.read,
        write_sampler_artifact=sampler_storage.write,
        list_checkpoints=_list_checkpoints,
        delete_checkpoint=_delete_checkpoint,
        checkpoint_root=CHECKPOINT_ROOT,
        reconcile_trainers=kick_trainers,
        # Every Modal recipe autoscales; this also covers recipes added after startup.
        trainer_autoscaling=lambda _: True,
        trainer_slots=trainer_slots,
        trainer_gpu_wait=gpu_wait(_trainer_function, _trainer_gpus),
        usage=SessionUsageWriter(usage_sink(APP_NAME), label_keys_from_env()),
    )


@app.function(
    image=image,
    name="server",
    region=FRONTEND_REGION,
    routing_region=FRONTEND_REGION,
    buffer_containers=2,
    timeout=20 * 60,
    volumes={
        CHECKPOINT_ROOT: checkpoint_volume,
        BULLETIN_ROOT: sampler_volume,
        USAGE_ROOT: usage_volume(APP_NAME),
    },
    secrets=[modal.Secret.from_name(API_SECRET_NAME, required_keys=["TINKER_API_KEY"])],
)
@modal.concurrent(max_inputs=128, target_inputs=16)
@modal.asgi_app(
    requires_proxy_auth=PLATFORM.get("requires_proxy_auth", False),
    label=PLATFORM.get("url_label"),
)
def server():
    return create_control_plane_app(
        _plane(),
        DEPLOYMENTS,
        api_key=os.environ["TINKER_API_KEY"],
        checkpoint_volume=CHECKPOINT_VOLUME_NAME,
        apps_status=_apps_status,
        deploy_apps=_start_app_deploy,
        stop_apps=_stop_apps,
        usage_sink=usage_sink(APP_NAME),
        openai_sample=execute_openai.remote_gen.aio,
        external_weights=sampler_storage,
    )


@app.function(
    image=image,
    region=FRONTEND_REGION,
    timeout=10 * 60,
    volumes={USAGE_ROOT: usage_volume(APP_NAME)},
)
def usage_rows(starting_on: str, ending_before: str) -> dict:
    """The window's usage rows and each session's labels, for `spindle usage`."""
    sink = usage_sink(APP_NAME)
    start, end = usage_window(starting_on, ending_before)
    rows = sink.read(start.timestamp(), end.timestamp())
    return {
        "rows": [asdict(row) for row in rows],
        "sessions": sink.sessions({row.session_id for row in rows if row.session_id}),
    }


APP_DEPLOY_CLAIM_S = 60.0


def _app_deploy_key(name: str) -> str:
    return f"app_deploy:{name}"


async def _app_exists(name: str) -> bool | None:
    """Whether the app is deployed, or None if Modal could not say."""
    try:
        await modal.App.lookup.aio(
            name, environment_name=PLATFORM["modal"]["environment"]
        )
    except modal.exception.NotFoundError:
        return False
    except Exception:
        logging.getLogger(__name__).exception("Looking up app %s", name)
        return None
    return True


async def _apps_status(definition) -> dict[str, str]:
    names = (definition.trainer_app_name, definition.inference_app_name)
    found = await asyncio.gather(*(_app_exists(name) for name in names))
    if all(found):
        return {"apps": "ready"}
    if None in found:
        return {"apps": "unknown"}
    record = await shared_kv().get(_app_deploy_key(definition.name))
    if record is None:
        return {"apps": "missing"}
    if "error" in record:
        return {"apps": "failed", "apps_error": record["error"]}
    if "call_id" not in record:
        claimed = time.time() - record["claimed_at"] < APP_DEPLOY_CLAIM_S
        return {"apps": "deploying" if claimed else "missing"}
    try:
        running = await _call_running(record["call_id"])
    except Exception as exc:
        return {"apps": "failed", "apps_error": str(exc)}
    return {"apps": "deploying" if running else "missing"}


async def _start_app_deploy(definition) -> None:
    """Deploy a registered config's missing apps in the background, once per name."""
    if (await _apps_status(definition))["apps"] in {"ready", "deploying", "unknown"}:
        return
    kv, key = shared_kv(), _app_deploy_key(definition.name)
    await kv.delete(key)
    if not (await kv.put_if_absent(key, {"claimed_at": time.time()})).created:
        return
    call = await deploy_apps.spawn.aio(definition.name)
    await kv.put(key, {"call_id": call.object_id})


async def _stop_apps(definition) -> None:
    await shared_kv().delete(_app_deploy_key(definition.name))
    for name in (definition.trainer_app_name, definition.inference_app_name):
        if await _app_exists(name) is not False:
            await asyncio.to_thread(_stop_app, name)
    # Pools deploy through the inference app, so none can start once it is stopped.
    await _stop_pools(definition.definition_id)


async def _stop_pools(definition_id: str) -> None:
    async def stop_lora(pool: LoraPoolSpec) -> None:
        if pool.stitch:
            await asyncio.to_thread(stop_lora_pool, pool)
        elif await _app_exists(pool.app_name) is not False:
            await asyncio.to_thread(_stop_app, pool.app_name)
        await shared_kv().delete(pool_key(pool))
        await shared_kv().delete(_lora_touch_key(pool))
        _lora_pool_gateways.pop(pool.app_name, None)

    registry = fft_pool_kv()

    async def stop_fft(key: str, spec: FFTPoolSpec) -> None:
        await asyncio.to_thread(_stop_app, spec.app_name)
        await registry.delete(key)
        await registry.delete(_touch_key(spec))

    fft_pools = [
        (key, spec)
        for key, value in await registry.list_items("fft_pool:")
        for spec in (FFTPoolSpec.from_dict(value),)  # ty: ignore[invalid-argument-type]
        if spec.definition_id == definition_id and spec.frontend == APP_NAME
    ]
    lora_pools = [
        LoraPoolSpec(definition_id, APP_NAME, stitch) for stitch in (True, False)
    ]
    await asyncio.gather(
        *(stop_lora(pool) for pool in lora_pools),
        *(stop_fft(*pool) for pool in fft_pools),
    )


def _stop_app(name: str) -> None:
    command = [sys.executable, "-m", "modal", "app", "stop", "-y", name]
    if environment := PLATFORM["modal"]["environment"]:
        command += ["--env", environment]
    result = subprocess.run(command, capture_output=True, text=True)
    if (
        result.returncode
        and "App is already stopped." not in result.stdout + result.stderr
        and "No App with name" not in result.stdout + result.stderr
    ):
        raise RuntimeError(f"stopping {name} failed: {result.stderr[-2000:]}")


def _deploy_app(deployment, role: str) -> None:
    command = [sys.executable, "-m", "modal", "deploy", "--tag", deployment_tag()]
    if environment := PLATFORM["modal"]["environment"]:
        command += ["--env", environment]
    command += ["-m", "spindle.providers.modal.deployment_worker_app"]
    env = {
        **os.environ,
        WORKER_CONFIG_ENV: deployment.model_dump_json(),
        WORKER_ROLE_ENV: role,
    }
    if role == "trainer" and runs_on_gb200(deployment.recipe.trainer_gpu):
        env["MODAL_FUNCTION_RUNTIME"] = "runc"
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"{role} deploy failed: {(result.stdout + result.stderr)[-2000:]}"
        )


@app.function(image=image, timeout=60 * 60)
async def deploy_apps(name: str) -> None:
    """Deploy a registered config's missing trainer and inference apps."""
    deployment = await module_for(name)
    try:
        for role, app_name in (
            ("trainer", deployment.trainer_app_name),
            ("inference", deployment.inference_app_name),
        ):
            exists = await _app_exists(app_name)
            if exists is None:
                raise RuntimeError(f"could not look up {app_name}")
            if not exists:
                await asyncio.to_thread(_deploy_app, deployment, role)
                try:
                    removed = await DEPLOYMENTS.get(name) is None
                except RegistryUnavailable:
                    removed = False  # a DELETE meanwhile stops the apps itself
                if removed:
                    # Removed while deploying; a DELETE before the app existed missed it.
                    await _stop_apps(deployment)
                    return
    except Exception as exc:
        await shared_kv().put(
            _app_deploy_key(name),
            {"call_id": modal.current_function_call_id(), "error": str(exc)},
        )
        raise
    await shared_kv().delete(_app_deploy_key(name))
    await _start_weights_download(name)


async def _lose_undefined_models() -> tuple[str, ...]:
    kv = shared_kv()
    lost = []
    for _, value in await kv.list_items("model:"):
        model = ModelRecord.model_validate(value)
        if await parameterization_for(model.engine_definition_id) is not None:
            continue
        await kv.delete(placement_key(model.model_id))
        await kv.delete(trainer_demand_key(model.model_id))
        lost.append(model.model_id)
    return tuple(lost)


async def _cleanup_fft_pools() -> tuple[str, ...]:
    active_latest = {
        FFTPoolSpec(
            model.engine_definition_id,
            model.model_id,
            True,
            0,
            frontend=APP_NAME,
        ).app_name
        for _, value in await shared_kv().list_items("model:")
        for model in (ModelRecord.model_validate(value),)
        if await parameterization_for(model.engine_definition_id) == "full"
    }
    stopped = []
    registry = fft_pool_kv()
    for key, value in await registry.list_items("fft_pool:"):
        try:
            spec = FFTPoolSpec.from_dict(value)  # ty: ignore[invalid-argument-type]
            if spec.latest:
                if spec.app_name in active_latest:
                    continue
            else:
                if await _last_touched(registry, spec, value) > (  # ty: ignore[invalid-argument-type]
                    time.time() - FFT_POOL_IDLE_TIMEOUT
                ):
                    continue
                try:
                    replicas = await ModalFlashPool(
                        spec.app_name,
                        "Server",
                    ).discover_replicas_async()
                except modal.exception.NotFoundError:
                    await registry.delete(key)
                    await registry.delete(_touch_key(spec))
                    continue
                if replicas:
                    continue
                await registry.delete(_touch_key(spec))
            await asyncio.to_thread(stop_pool, spec)
            await registry.delete(key)
            stopped.append(spec.app_name)
            if not spec.latest and await registry.get(_touch_key(spec)) is not None:
                await ensure_fft_pool.spawn.aio(spec.as_dict())
        except Exception:
            # Retain failed entries for retry without starving unrelated pools.
            logging.getLogger(__name__).exception("Failed to clean FFT pool %s", key)
    return tuple(stopped)


async def _cleanup_lora_pools() -> tuple[str, ...]:
    """Ask for a stop of each idle pool; returns their app names."""
    models = await _lora_models()
    idle = []
    for key, value in await shared_kv().list_items("lora_pool:"):
        try:
            spec = LoraPoolSpec.from_dict(value)  # ty: ignore[invalid-argument-type]
            if spec.app_name in models:
                continue
            if not await _lora_pool_is_idle(spec, value):  # ty: ignore[invalid-argument-type]
                continue
            await ensure_lora_pool.spawn.aio(spec.as_dict(), value)  # ty: ignore[invalid-argument-type]
            idle.append(spec.app_name)
        except Exception:
            # One failed stop must not starve cleanup of other shared pools.
            logging.getLogger(__name__).exception("Failed to clean LoRA pool %s", key)
    return tuple(idle)


async def _lora_models() -> dict[str, set[str]]:
    """The live models of each LoRA pool, by the pool's app name."""
    models: dict[str, set[str]] = {}
    for _, value in await shared_kv().list_items("model:"):
        model = ModelRecord.model_validate(value)
        if await parameterization_for(model.engine_definition_id) == "lora":
            pool = await _lora_pool(model.engine_definition_id)
            models.setdefault(pool.app_name, set()).add(model.model_id)
    return models


async def _withdraw_stale_adapters() -> None:
    """Free replicas' disks: Stitch stages every active version on every new replica."""
    models = await _lora_models()

    async def withdraw(key: str, record: dict) -> None:
        pool = LoraPoolSpec.from_dict(record)
        try:
            await withdraw_stale(pool, record, models.get(pool.app_name, set()))
        except Exception:
            logging.getLogger(__name__).exception("Failed to withdraw from %s", key)

    await asyncio.gather(
        *(
            withdraw(key, value)
            for key, value in await shared_kv().list_items("lora_pool:")
            if isinstance(value, dict) and "start_id" in value
        )
    )


@app.function(
    image=image,
    schedule=SWEEP_PERIOD,
    volumes={USAGE_ROOT: usage_volume(APP_NAME)},
    # Its session sweep writes labels, so it reads SPINDLE_USAGE_LABEL_KEYS like the server.
    secrets=[proxy_secret, modal.Secret.from_name(API_SECRET_NAME)],
)
def cleaner():
    async def run() -> None:
        plane = _plane()
        try:
            await prune_queue_events(plane.kv, plane.clock() - RECENT_WINDOW_S)
        except Exception:
            logging.getLogger(__name__).exception("prune queue events")
        await plane.sweep_idle_sessions(SESSION_IDLE_TIMEOUT)
        await plane.sweep_idle_models(SESSION_IDLE_TIMEOUT)
        await plane.sweep_idle_engines()
        await _lose_undefined_models()
        await _cleanup_fft_pools()
        await _cleanup_lora_pools()
        try:
            async with asyncio.timeout(60.0):
                await _withdraw_stale_adapters()
        except Exception:
            logging.getLogger(__name__).exception("withdraw stale adapters")
        # Run capture TTL sweep after idle GPU sweeps with a bounded time budget.
        if plane.capture_store is not None:
            try:
                async with asyncio.timeout(60.0):
                    await plane.capture_store.expire_before(plane.clock())
            except Exception:
                logging.getLogger(__name__).exception("expire stability captures")

    try:
        asyncio.run(run())
    finally:
        # Last, so a slow Volume never delays freeing idle GPUs.
        try:
            usage_sink(APP_NAME).compact()
        except Exception:
            logging.getLogger(__name__).exception("compact usage")
