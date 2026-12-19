"""Factories for a scoped app and its zero-minimum pinned sampler apps."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, replace
from types import SimpleNamespace

import modal
from fastapi import HTTPException
from huggingface_hub import snapshot_download
from modal.config import config

from spindle.control_plane import create_control_plane_app
from spindle.engines import Engine, gpu_count
from spindle.inference.sampling import sample_task
from spindle.inference.serving import (
    SGLANG_ENV,
    retire_container,
    start_fft_sidecar,
    start_sglang,
    supervise_children,
    terminate,
    wait_http,
)
from spindle.providers.modal.scoped_pool import set_minimum
from spindle.telemetry.otlp import sample_trace

from .app_tags import app_tags
from .checkpoint_storage import ModalCheckpointStorage
from .engines import ModalEnginePlatform
from .fft_pool import proxy_auth_headers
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
from .scoped_pool import ScopedFlashPool
from .serve import run_engine_with_backend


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


class _ScopedSampler:
    sidecar = None
    sglang = None
    shutdown = None

    @modal.enter()
    def start(self) -> None:
        self.shutdown = threading.Event()
        settings = json.loads(os.environ["SPINDLE_SCOPED_SAMPLER"])
        registry_name = settings["registry_name"]
        slot = settings["slot"]
        run_id = settings["model_id"]
        if slot is not None:
            run_id = modal.Dict.from_name(registry_name)[f"slot:{slot}"]
        self.sglang = start_sglang(
            settings["model_path"],
            port=8001,
            context_length=settings["context_length"],
            max_loras_per_batch=1,
            max_loaded_loras=1,
            max_lora_rank=1,
            parallel_world_size=settings["parallel_world_size"],
            enable_lora=False,
            weight_update_staging="cpu",
            **settings["sampling"],
        )
        wait_http("http://127.0.0.1:8001/health", self.sglang, 1800)
        self.sidecar = start_fft_sidecar(
            port=8000,
            sglang_port=8001,
            bulletin_root="/bulletin",
            bulletin_volume=settings["bulletin_volume"],
            run_id=run_id,
            pinned_version=settings["version"],
            scoped_registry=registry_name if slot is not None else None,
        )
        self.supervisor = supervise_children(
            self.sglang,
            self.sidecar,
            stop=self.shutdown,
            on_exit=retire_container,
        )
        wait_http("http://127.0.0.1:8000/health", self.sidecar, 1800)

    @modal.exit()
    def stop(self) -> None:
        if self.shutdown is not None:
            self.shutdown.set()
        terminate(self.sidecar)
        terminate(self.sglang)


def register_sampler(
    app,
    *,
    engine,
    image,
    assets,
    bulletin,
    registry_name,
    slot,
    model_id,
    version,
    pool,
    proxy_secret,
    name,
):
    sampling = asdict(engine.sampling)
    sampling.pop("target_concurrency")
    settings = {
        "model_path": engine.training.hf_checkpoint,
        "context_length": engine.training.seq_length,
        "parallel_world_size": gpu_count(engine.sampler_gpu),
        "sampling": sampling,
        "bulletin_volume": bulletin.name,
        "registry_name": registry_name,
        "slot": slot,
        "model_id": model_id,
        "version": version,
    }

    # Latest min is activated only after its model has been assigned.
    return app.server(
        name=name,
        include_source=False,
        image=image,
        gpu=engine.sampler_gpu,
        cpu=engine.sampler_cpu,
        memory=engine.sampler_memory,
        env={**SGLANG_ENV, "SPINDLE_SCOPED_SAMPLER": json.dumps(settings)},
        volumes={"/assets": assets, "/bulletin": bulletin},
        min_containers=0,
        max_containers=pool.max_containers,
        scaledown_window=pool.scaledown_window,
        target_concurrency=engine.sampling.target_concurrency,
        startup_timeout=1800,
        exit_grace_period=120,
        port=8000,
    )(_ScopedSampler)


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
            "SPINDLE_BULLETIN_VOLUME": "spindle-snapshot-bulletin",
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
    assets = modal.Volume.from_name("spindle-model-assets", create_if_missing=True)
    bulletin = modal.Volume.from_name(
        "spindle-snapshot-bulletin", create_if_missing=True, version=2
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

    servers = [
        register_sampler(
            app,
            engine=engine,
            image=sampler_image,
            assets=assets,
            bulletin=bulletin,
            registry_name=registry_name,
            slot=None,
            model_id="base",
            version=0,
            pool=pinned,
            proxy_secret=proxy_secret,
            name="base_sampler",
        )
    ]
    servers.extend(
        register_sampler(
            app,
            engine=engine,
            image=sampler_image,
            assets=assets,
            bulletin=bulletin,
            registry_name=registry_name,
            slot=i,
            model_id=None,
            version=None,
            pool=latest,
            proxy_secret=proxy_secret,
            name="latest_sampler" if max_trainers == 1 else f"latest_sampler_{i}",
        )
        for i in range(max_trainers)
    )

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
        if action == "claim":
            route = await claim_model(
                registry, shared_kv(), engines, engine.name, model_id
            )
            if latest.min_containers:
                await set_minimum.aio(route["function_id"], latest.min_containers)
            return route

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
            return (await registry.get.aio("routes"))[0]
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
            gateway = ScopedFlashPool(route).gateway_url()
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

    return app, api, manage, servers, prepare_assets, sampler_image
