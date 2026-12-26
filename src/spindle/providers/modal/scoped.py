"""Factories for a scoped app and its Stitch v0.2.1 FFT sampler pools."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any

import modal
from fastapi import HTTPException
from huggingface_hub import snapshot_download
from modal.config import config
from stitch import (
    PoolConfig,
    RunConfig,
    SGLangConfig,
    StitchClient,
    create_run,
    stop_run,
)

from spindle.control_plane import create_control_plane_app
from spindle.engines import Engine, gpu_count
from spindle.inference.fft_bulletin import FFTSnapshotBulletin, VersionRef
from spindle.inference.sampling import sample_task
from spindle.inference.serving import SGLANG_ENV
from spindle.telemetry.otlp import sample_trace

from .app_tags import app_tags
from .checkpoint_storage import ModalCheckpointStorage
from .engines import ModalEnginePlatform
from .fft_pool import fft_versions_root, proxy_auth_headers
from .image_dependencies import CORE_PACKAGES, STITCH_PACKAGE, TINKER_PACKAGE
from .kernel_cache import KERNEL_CACHE_ENV, KERNEL_CACHE_ROOT, kernel_cache_volume
from .kv import ModalSessionKeyValueStores, shared_kv
from .megatron_image import image as default_trainer_image
from .rollout_image import image_01_c4182b2 as default_sampler_image
from .sampling import ModalSamplingTaskPlatform
from .sampler_storage import ModalSamplerStorage
from .scoped_assignment import claim_model
from .scoped_control import ScopedControlPlane
from .scoped_pins import forget_pin_route, pin_demand, publish_pin, touch_pin
from .serve import run_engine_with_backend

ASSETS_VOLUME_NAME = "spindle-model-assets"
BULLETIN_VOLUME_NAME = "spindle-snapshot-bulletin"


def control_image(*extra_packages):
    return (
        modal.Image.debian_slim()
        .apt_install("git")
        .pip_install(
            *CORE_PACKAGES,
            STITCH_PACKAGE,
            TINKER_PACKAGE,
            "huggingface-hub",
            *extra_packages,
        )
        .add_local_python_source("spindle")
    )


def _scalar_resource(value):
    return value[0] if isinstance(value, tuple) else value


def _scoped_server_args(engine: Engine) -> dict[str, str]:
    world = gpu_count(engine.sampler_gpu)
    sampling = engine.sampling
    args: dict[str, str] = {
        "--tp-size": str(world),
        "--context-length": str(engine.training.seq_length),
        "--mem-fraction-static": str(sampling.memory_fraction),
        "--max-running-requests": str(sampling.max_running_requests),
        "--schedule-policy": sampling.schedule_policy,
    }
    dp_size = world // sampling.tensor_parallel_size
    if dp_size > 1:
        args["--dp-size"] = str(dp_size)
        args["--enable-dp-attention"] = ""
    if sampling.expert_parallel_size > 1:
        args["--ep-size"] = str(sampling.expert_parallel_size)
        moe_dp = world // (
            sampling.expert_parallel_size * sampling.expert_tensor_parallel_size
        )
        if moe_dp > 1:
            args["--moe-dp-size"] = str(moe_dp)
    if sampling.max_queued_requests is not None:
        args["--max-queued-requests"] = str(sampling.max_queued_requests)
    return args


def build_scoped_stitch_run_config(
    engine: Engine,
    *,
    run_id: str,
    model_id: str,
    pool,
    image: str,
) -> RunConfig:
    model_path = engine.training.hf_checkpoint or (
        "/assets/" + engine.model.rsplit("/", 1)[-1]
    )
    return RunConfig(
        run_id=run_id,
        image=image,
        volumes={
            "/assets": ASSETS_VOLUME_NAME,
            "/bulletin": BULLETIN_VOLUME_NAME,
        },
        checkpoint=model_path,
        versions=fft_versions_root(model_id),
        engine=SGLangConfig(
            server_args=_scoped_server_args(engine),
            env=dict(SGLANG_ENV),
            pause_mode="in_place",
        ),
        pool=PoolConfig(
            gpu=engine.sampler_gpu,
            cpu=_scalar_resource(engine.sampler_cpu),
            memory=_scalar_resource(engine.sampler_memory),
            min_containers=int(pool.min_containers),
            max_containers=int(pool.max_containers),
            scaledown_window=int(pool.scaledown_window),
            target_concurrency=float(engine.sampling.target_concurrency),
            startup_timeout=1800,
            exit_grace_period=120,
            autoscale=False,
        ),
    )


def deploy_scoped_stitch_pool(
    engine: Engine,
    *,
    run_id: str,
    model_id: str,
    version: int | None,
    latest: bool,
    pool,
    image: str,
) -> dict[str, Any]:
    run_config = build_scoped_stitch_run_config(
        engine, run_id=run_id, model_id=model_id, pool=pool, image=image
    )
    run = create_run(run_config)
    client = StitchClient(run.url, timeout=60.0)
    if latest or not version:
        start_version = -1
        reply = client.start(-1)
    else:
        start_version = int(version)
        ref = VersionRef(model_id, start_version)
        try:
            pub = FFTSnapshotBulletin("/bulletin").publication_payload(ref)
        except FileNotFoundError:
            pub = {
                "manifest": f"updates/{ref.identity}/model.safetensors.index.json",
                "path": f"updates/{ref.identity}",
                "version": start_version,
                "base_version": start_version - 1,
            }
        reply = client.start(start_version, publication=pub)
    return {
        "url": str(reply["inference_url"]).rstrip("/"),
        "control_url": run.url.rstrip("/"),
        "run_id": run_id,
        "app_name": run.app_name,
        "start_id": str(reply["start_id"]),
        "start_version": start_version,
    }


def _run_trainer(instance_id: str) -> None:
    settings = json.loads(os.environ["SPINDLE_SCOPED_TRAINER"])
    revision = config["image_id"]
    run_engine_with_backend(
        shared_kv(),  # ty: ignore[invalid-argument-type]
        "spindle.backends.megatron_fft:build_executor",
        definition_id=settings["name"],
        revision=revision,
        instance_id=instance_id,
        nproc=settings["nproc"],
        max_models=1,
        notify_reconciler=False,
        backend_env={
            **KERNEL_CACHE_ENV,
            **settings["backend_env"],
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "SPINDLE_BACKEND_CONFIG": json.dumps(settings["backend_config"]),
            "SPINDLE_BASE_MODEL": settings["model"],
            "SPINDLE_DEFINITION_ID": settings["name"],
            "SPINDLE_DEFINITION_REVISION": revision,
            "SPINDLE_CHECKPOINT_VOLUME": settings["checkpoint_volume"],
            "SPINDLE_BULLETIN_ROOT": "/bulletin",
            "SPINDLE_BULLETIN_VOLUME": BULLETIN_VOLUME_NAME,
            "SPINDLE_SCOPED_REGISTRY": os.environ["SPINDLE_SCOPED_REGISTRY"],
        },
    )


def build_app(
    engine: Engine,
    name,
    registry_name,
    api_key,
    max_trainers,
    latest,
    pinned,
    checkpoint_volume_name,
    proxy_secret,
    *,
    telemetry_secret=None,
):
    engine = replace(
        engine,
        training=replace(
            engine.training,
            hf_checkpoint=engine.training.hf_checkpoint
            or "/assets/" + engine.model.rsplit("/", 1)[-1],
        ),
    )
    app = modal.App(name, tags=app_tags("scoped", model=engine.model))
    image = control_image()
    trainer_image = engine.trainer_image or default_trainer_image
    sampler_image = engine.sampler_image or default_sampler_image
    assets = modal.Volume.from_name(ASSETS_VOLUME_NAME, create_if_missing=True)
    bulletin = modal.Volume.from_name(
        BULLETIN_VOLUME_NAME, create_if_missing=True, version=2
    )
    checkpoints = modal.Volume.from_name(
        checkpoint_volume_name, create_if_missing=True, version=2
    )
    telemetry_secrets = [telemetry_secret] if telemetry_secret is not None else []
    api_secret = modal.Secret.from_dict({"TINKER_API_KEY": api_key})

    @app.function(
        name="prepare_assets",
        image=image,
        serialized=True,
        volumes={"/assets": assets},
        timeout=3600,
    )
    def prepare_assets():
        # Let HF validate/resume the snapshot. config.json alone can survive an
        # interrupted download without the model's weight shards or tokenizer.
        snapshot_download(
            engine.model,
            revision=engine.revision,
            local_dir=engine.training.hf_checkpoint,
        )
        assets.commit()

    trainer_settings = {
        "name": engine.name,
        "model": engine.model,
        "nproc": gpu_count(engine.trainer_gpu),
        "backend_env": engine.backend_env,
        "backend_config": {
            "megatron": asdict(engine.training),
            "checkpoint_dir": "/checkpoints",
        },
        "checkpoint_volume": checkpoint_volume_name,
    }
    trainer = app.function(
        name="trainer",
        image=trainer_image,
        include_source=False,
        gpu=engine.trainer_gpu,
        cpu=engine.trainer_cpu,
        env={
            "SPINDLE_SCOPED_REGISTRY": registry_name,
            "SPINDLE_SCOPED_TRAINER": json.dumps(trainer_settings),
        },
        memory=engine.trainer_memory,
        timeout=engine.trainer_timeout,
        min_containers=0,
        max_containers=max_trainers,
        single_use_containers=True,
        retries=0,
        volumes={
            "/assets": assets,
            "/bulletin": bulletin,
            "/checkpoints": checkpoints,
            KERNEL_CACHE_ROOT: kernel_cache_volume,
        },
        secrets=[*telemetry_secrets, api_secret, proxy_secret],
    )(_run_trainer)

    async def spawn_engine(definition_id, instance_id):
        call = await trainer.spawn.aio(instance_id)
        return call.object_id

    @app.function(
        name="manage",
        image=image,
        serialized=True,
        max_containers=1,
        timeout=3600,
        retries=0,
        secrets=[proxy_secret],
    )
    async def manage(action, model_id=None, version=None, lease=None, route=None):
        registry = modal.Dict.from_name(registry_name)
        if action == "close":
            await registry.put.aio("closing", True)
            for run_id in await registry.get.aio("stitch_runs") or []:
                await asyncio.to_thread(stop_run, run_id, clear_state=True)
            return
        if action == "forget_pin_route":
            return await forget_pin_route(registry, model_id, route)
        if await registry.get.aio("closing"):
            raise RuntimeError("deployment is closing")
        engines = ModalEnginePlatform(shared_kv(), spawn_engine)
        if action == "warm":
            instance = await engines.ensure_instance(engine.name)
            deadline = time.monotonic() + 3500
            while time.monotonic() < deadline:
                record = await engines.get_instance(instance.instance_id)
                if record and record.state == "running":
                    return record.instance_id
                if record and record.terminal:
                    raise RuntimeError("trainer failed during warmup")
                await asyncio.sleep(2)
            raise TimeoutError("trainer warmup exceeded deadline")
        if action == "base":
            existing = await registry.get.aio("base_route")
            if existing:
                return existing
            run_id = f"{name}-base"
            image_id = await registry.get.aio("sampler_image_id")
            deployed = await asyncio.to_thread(
                deploy_scoped_stitch_pool,
                engine,
                run_id=run_id,
                model_id="base",
                version=0,
                latest=False,
                pool=pinned,
                image=image_id,
            )
            runs = list(await registry.get.aio("stitch_runs") or [])
            if run_id not in runs:
                runs.append(run_id)
                await registry.put.aio("stitch_runs", runs)
            await registry.put.aio("base_route", deployed)
            return deployed
        if action == "claim":
            previous = await registry.get.aio("slot:0")
            if not await registry.get.aio("routes"):
                await registry.put.aio("routes", [{}, {}])
            await claim_model(registry, shared_kv(), engines, engine.name, model_id)
            if previous and previous != model_id:
                old_route = await registry.get.aio("model:" + previous)
                if isinstance(old_route, dict) and old_route.get("run_id"):
                    await asyncio.to_thread(
                        stop_run, old_route["run_id"], clear_state=True
                    )
            current_route = await registry.get.aio("model:" + model_id)
            if not (isinstance(current_route, dict) and current_route.get("url")):
                digest = hashlib.sha256(str(model_id).encode()).hexdigest()[:10]
                run_id = f"{name}-{digest}-latest"
                image_id = await registry.get.aio("sampler_image_id")
                current_route = await asyncio.to_thread(
                    deploy_scoped_stitch_pool,
                    engine,
                    run_id=run_id,
                    model_id=str(model_id),
                    version=0,
                    latest=True,
                    pool=latest,
                    image=image_id,
                )
                runs = list(await registry.get.aio("stitch_runs") or [])
                if run_id not in runs:
                    runs.append(run_id)
                    await registry.put.aio("stitch_runs", runs)
                await registry.put.aio("model:" + model_id, current_route)
            return current_route

        if action == "pin_demand":
            return await pin_demand(registry, now=time.time(), routes=route)
        if action == "pin_route":
            return await publish_pin(registry, model_id, route, now=time.time())
        if action == "release_pinned":
            await touch_pin(
                registry,
                f"pinned:{model_id}:{version}",
                now=time.time(),
                lease=lease,
                release=True,
            )
            return
        if action == "pinned":
            key = f"pinned:{model_id}:{version}"
            await touch_pin(registry, key, now=time.time(), lease=lease)
            return await registry.get.aio(key)
        raise ValueError(f"unknown action: {action}")

    async def route_for(model_id, version, is_latest):
        registry = modal.Dict.from_name(registry_name)
        if await registry.get.aio("closing"):
            raise RuntimeError("deployment is closing")
        if model_id is None:
            return await manage.remote.aio("base")
        if is_latest:
            if await registry.get.aio("slot:0") != model_id:
                raise HTTPException(
                    410, "sampling model was replaced; use a new sampling client"
                )
            route = await registry.get.aio("model:" + model_id)
            if not route:
                raise ValueError("no latest pool assigned to model")
            return route
        return await manage.remote.aio("pinned", model_id, version)

    @app.function(
        name="execute_sample",
        image=image,
        serialized=True,
        timeout=3600,
        retries=0,
        secrets=[*telemetry_secrets, proxy_secret],
    )
    @modal.concurrent(max_inputs=128)
    async def execute_sample(task):
        pinned_request = task["model_id"] is not None and not task.get("latest")
        lease = uuid.uuid4().hex if pinned_request else None
        if pinned_request:

            async def gateway():
                # Resolve again and refresh demand on every retry, including when
                # cleanup raced with a new request or an old app URL disappeared.
                route = await manage.remote.aio(
                    "pinned", task["model_id"], task.get("publish_version"), lease
                )
                return (route["url"].rstrip("/"),) if route else ()
        else:
            route = await route_for(
                task["model_id"], task.get("publish_version"), task.get("latest")
            )
            gateway = route["url"].rstrip("/")
        try:
            stats = {}
            with sample_trace(task, stats):
                return await sample_task(
                    task,
                    gateway,
                    data_parallel_size=gpu_count(engine.sampler_gpu)
                    // engine.sampling.tensor_parallel_size,
                    headers=proxy_auth_headers(),
                    context_length=engine.training.seq_length,
                    stats=stats,
                )
        finally:
            if pinned_request:
                try:
                    await manage.remote.aio(
                        "release_pinned",
                        task["model_id"],
                        task.get("publish_version"),
                        lease,
                    )
                except Exception:
                    # A cleanup outage must not discard a completed sample.
                    # The bounded lease still permits eventual reclamation.
                    logging.getLogger(__name__).exception(
                        "pinned lease release failed; lease will expire"
                    )

    @app.function(
        name="api",
        image=image,
        serialized=True,
        timeout=1200,
        secrets=[*telemetry_secrets, api_secret],
        volumes={"/checkpoints": checkpoints, "/bulletin": bulletin},
    )
    @modal.concurrent(max_inputs=128)
    @modal.asgi_app(requires_proxy_auth=False)
    def api():
        async def prepare_model(model):
            if model.spec.get("rollout"):
                raise ValueError(
                    "configure sampler pool limits on spindle.run, not model creation"
                )
            await manage.remote.aio("claim", model.model_id)

        async def ensure_pool(session):
            await route_for(session.model_id, session.publish_version, session.latest)

        async def spawn_sampling(task):
            call = await execute_sample.spawn.aio(asdict(task))
            return call.object_id

        stores = ModalSessionKeyValueStores()
        storage = ModalCheckpointStorage(checkpoints)
        sampler_storage = ModalSamplerStorage(bulletin)
        plane = ScopedControlPlane(
            shared_kv(),
            ModalEnginePlatform(shared_kv(), spawn_engine),
            session_idle_timeout=None,
            prepare_model=prepare_model,
            ensure_sampling_pool=ensure_pool,
            sampling_task_stores=stores,
            sampling_tasks=ModalSamplingTaskPlatform(stores, spawn_sampling),
            read_checkpoint_metadata=storage.read_metadata,
            read_sampler_artifact=sampler_storage.read,
            write_sampler_artifact=sampler_storage.write,
            list_checkpoints=storage.list,
            delete_checkpoint=storage.delete,
            checkpoint_root=storage.root,
        )
        definition = SimpleNamespace(
            definition_id=engine.name,
            name=engine.name,
            model=engine.model,
            weights_repo=engine.model,
            parameterization="full",
            max_context_length=engine.training.seq_length,
        )
        return create_control_plane_app(
            plane,
            (definition,),
            api_key=os.environ["TINKER_API_KEY"],
            checkpoint_volume=checkpoint_volume_name,
        )

    return app, api, manage, [], prepare_assets, sampler_image
