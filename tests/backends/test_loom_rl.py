"""Stock SDK RL on two-layer models. Run with the Loom source and its dev dependencies."""

from __future__ import annotations

import json
import math
from contextlib import closing
from pathlib import Path
from statistics import mean
from typing import cast

import httpx
import pytest
import tinker

from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.engine.api import Executor
from spindle.engine.backend_http import HttpBackendClient, create_backend_app
from spindle.engine.spmd import DistributedExecutor
from spindle.inference.bulletin import SnapshotBulletin
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
    LocalSamplingTaskPlatform,
)
from tests.support import serve

loom = pytest.importorskip("loom")
pytest.importorskip("loom.kernels.attention._testing")

from spindle.backends.loom_lora import LoomBackend  # noqa: E402
from tests.backends.loom_reference import Sampler, cpu_models  # noqa: E402


async def _metadata(uri: str) -> dict[str, object]:
    return json.loads((Path(uri) / "metadata.json").read_text())


def _rollout(
    client: tinker.TrainingClient, service: tinker.ServiceClient, step: int
) -> list[tinker.Datum]:
    path = client.save_weights_for_sampler(f"step-{step}").result(timeout=30).path
    sampler = service.create_sampling_client(model_path=path)
    prompt = [1, 7, 13, 2]
    sequences = (
        sampler.sample(
            prompt=tinker.ModelInput.from_ints(prompt),
            num_samples=8,
            sampling_params=tinker.SamplingParams(max_tokens=1, seed=42 + step),
        )
        .result(timeout=30)
        .sequences
    )
    rewards = [float(s.tokens[0] % 2 == 0) for s in sequences]
    assert set(rewards) == {0, 1}
    data = []
    baseline = mean(rewards)
    shape = [len(prompt)]
    masked = len(prompt) - 1
    for sequence, reward in zip(sequences, rewards, strict=True):
        assert sequence.logprobs
        data.append(
            tinker.Datum(
                model_input=tinker.ModelInput.from_ints(prompt),
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData(
                        [*prompt[1:], sequence.tokens[0]], "int64", shape
                    ),
                    "logprobs": tinker.TensorData(
                        [-1000.0] * masked + [sequence.logprobs[0]], "float32", shape
                    ),
                    "advantages": tinker.TensorData(
                        [0.0] * masked + [reward - baseline], "float32", shape
                    ),
                },
            )
        )
    return data


def _update(client: tinker.TrainingClient, data: list[tinker.Datum]) -> float:
    result = client.forward_backward(data, "importance_sampling").result(timeout=30)
    for datum, row in zip(data, result.loss_fn_outputs, strict=True):
        assert row["logprobs"].data[-1] == pytest.approx(
            datum.loss_fn_inputs["logprobs"].data[-1], abs=2e-5
        )
    assert result.metrics["loss:sum"] == pytest.approx(0.0, abs=2e-5)
    step = client.optim_step(tinker.AdamParams(learning_rate=1e-3)).result(timeout=30)
    assert step.metrics
    norm = step.metrics["grad_norm:mean"]
    assert 0 < norm < math.inf
    after = client.forward(data, "importance_sampling").result(timeout=30)
    assert after.metrics["loss:sum"] < -1e-4
    return after.metrics["loss:sum"]


@pytest.mark.usefixtures("sdk_garbage_collected_off_loop")
@pytest.mark.parametrize(
    "kind,recipe",
    [
        ("gpt_oss", "gpt-oss-20b-lora-32k-loom"),
        ("qwen3", "qwen3-4b-lora-32k-loom"),
        ("qwen35", "qwen35-4b-lora-32k-loom"),
        ("qwen35_moe", "qwen35-35b-a3b-lora-32k-loom"),
    ],
)
def test_loom_rl(
    kind: str, recipe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    definition = DeploymentConfig.create(load(config_path(recipe)))
    deployments = [definition]
    if kind == "qwen35":
        deployments.insert(
            0, DeploymentConfig.create(load(config_path("qwen35-4b-lora-32k")))
        )
    checkpoints = tmp_path / "checkpoints"
    bulletin = tmp_path / "bulletin"
    monkeypatch.setenv("SPINDLE_DEFINITION_ID", definition.definition_id)
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(bulletin))
    monkeypatch.delenv("SPINDLE_CHECKPOINT_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    with cpu_models(kind) as (model, reference):
        backend = LoomBackend(
            model,
            loom.TrainingConfig(
                activation_checkpointing=None,
                microbatch_tokens=12,  # Split eight rollouts over three microbatches.
                head_chunk_size=8,
            ),
            base_model=definition.model,
            revision=definition.recipe.weights_revision,
            checkpoint_dir=checkpoints,
        )
        worker = create_backend_app(cast(Executor, DistributedExecutor(backend)))
        plane = ControlPlane(
            InMemoryKeyValueStore(),
            LocalEnginePlatform(
                definition.definition_id,
                lambda: HttpBackendClient(
                    "http://backend", transport=httpx.ASGITransport(app=worker)
                ),
                max_models=2,
                supported_captures=frozenset(),
                auto_apply_mask=False,
            ),
            checkpoint_root=str(checkpoints),
            read_checkpoint_metadata=_metadata,
            sampling_tasks=LocalSamplingTaskPlatform(
                Sampler(reference, SnapshotBulletin(bulletin))
            ),
        )
        app = create_control_plane_app(
            plane, tuple(deployments), api_key="tml-test", retrieve_window=5.0
        )
        with closing(backend), serve(app) as url:
            service = tinker.ServiceClient(base_url=url, api_key="tml-test")
            trainer = service.create_lora_training_client(
                base_model=definition.name, rank=4, seed=41
            )
            assert trainer.get_info().model_data.model_name == definition.model
            _update(trainer, _rollout(trainer, service, 0))
            saved = trainer.save_state("resume").result(timeout=30)
            resumed = service.create_training_client_from_state_with_optimizer(
                saved.path
            )
            data = _rollout(trainer, service, 1)
            assert _update(trainer, data) == _update(resumed, data)
