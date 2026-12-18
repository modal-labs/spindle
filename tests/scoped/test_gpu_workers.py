"""Scoped GPU images can run a different Python minor version from the client."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import modal
import pytest

from spindle.engines import qwen3_5_4b_full_64k
from spindle.providers.modal import scoped
from spindle.run import Pool

Workers = dict[str, tuple[dict[str, str], Callable[..., Any]]]


@pytest.fixture
def workers() -> Workers:
    entries = {}

    def register(
        app: modal.App,
        *,
        name: str,
        env: dict[str, str] | None = None,
        **options: object,
    ) -> Callable[..., Any]:
        def decorate(worker: Callable[..., Any]) -> Callable[..., Any]:
            if options.get("gpu"):
                assert not options.get("serialized")
                module = importlib.import_module(worker.__module__)
                entries[name] = env or {}, getattr(module, worker.__qualname__)
            return worker

        return decorate

    engine = replace(qwen3_5_4b_full_64k(), backend_env={"TRAINER_ONLY": "1"})
    with (
        patch.object(modal.App, "function", register),
        patch.object(modal.App, "server", register),
    ):
        scoped.build_app(
            engine,
            "test",
            "registry",
            "test-key",
            1,
            Pool(),
            Pool(),
            "test-checkpoints",
            modal.Secret.from_dict({}),
        )
    return entries


def test_scoped_trainer_uses_its_runtime_image_revision(
    workers: Workers,
) -> None:
    env, trainer = workers["trainer"]
    with (
        patch.dict(os.environ, env),
        patch.object(scoped, "config", {"image_id": "im-running"}),
        patch.object(scoped, "shared_kv"),
        patch.object(scoped, "run_engine_with_backend") as launch,
    ):
        trainer("instance")
    settings = launch.call_args.kwargs
    assert settings["nproc"] == 4
    backend = settings["backend_env"]
    assert (
        backend["SPINDLE_DEFINITION_REVISION"] == settings["revision"] == "im-running"
    )
    assert backend["SPINDLE_CHECKPOINT_VOLUME"] == "test-checkpoints"
    assert backend["TRAINER_ONLY"] == "1"
    training = json.loads(backend["SPINDLE_BACKEND_CONFIG"])["megatron"]
    assert training["hf_checkpoint"] == "/assets/Qwen3.5-4B"


@pytest.mark.parametrize(
    "name,model,version,registry",
    [
        ("base_sampler", "base", 0, None),
        ("latest_sampler", "session:train:1", None, "registry"),
    ],
)
def test_scoped_sampler_resolves_slot_at_startup(
    workers: Workers,
    name: str,
    model: str,
    version: int | None,
    registry: str | None,
) -> None:
    env, sampler = workers[name]
    assert "TRAINER_ONLY" not in json.dumps(env)
    with (
        patch.dict(os.environ, env),
        patch.object(
            modal.Dict, "from_name", return_value={"slot:0": "session:train:1"}
        ),
        patch.object(scoped, "start_sglang") as sglang,
        patch.object(scoped, "start_fft_sidecar") as sidecar,
        patch.object(scoped, "supervise_children"),
        patch.object(scoped, "wait_http"),
    ):
        sampler().start()
    assert sglang.call_args.args == ("/assets/Qwen3.5-4B",)
    assert sglang.call_args.kwargs["context_length"] == 65536
    assert "target_concurrency" not in sglang.call_args.kwargs
    assert sidecar.call_args.kwargs["run_id"] == model
    assert sidecar.call_args.kwargs["pinned_version"] == version
    assert sidecar.call_args.kwargs["scoped_registry"] == registry
