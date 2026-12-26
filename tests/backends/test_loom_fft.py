"""Unit tests for Loom FFT config validation, lifecycle, GpuDeltaSync round-trip, and DCP checkpoints."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from stitch import ModeConflictError
from tinker import AdamParams, Datum, LoraConfig, ModelInput

from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
from spindle.backends.fft_publication import StitchFFTControlTarget
from spindle.backends.loom_config import LoomBackendConfig
from spindle.configuration import BaseConfig
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.errors import EngineSaturated
from spindle.providers.modal import deployment_apps


def _fft_recipe() -> BaseConfig:
    recipe = deepcopy(load(config_path("qwen35-0-8b-lora-32k-loom")))
    recipe.name = "qwen35-0-8b-fft-32k-loom"
    recipe.parameterization = "full"
    recipe.trainer_max_clients_per_instance = 1
    recipe.sampler_persistence_concurrency = 1
    recipe.checkpoint_persistence_concurrency = 1
    recipe.loom_cfg = {k: v for k, v in recipe.loom_cfg.items() if k != "max_lora_rank"}
    recipe.inference_image = "sglang-stitch-v1.0.1"
    recipe.trainer_image = "loom-v0.4.0-export"
    return recipe


def test_loom_fft_config_validation() -> None:
    recipe = _fft_recipe()
    cfg = LoomBackendConfig.from_recipe(recipe, "/assets/qwen")
    assert cfg.parameterization == "full"
    assert cfg.max_lora_rank is None
    assert cfg.num_adapters == 1

    # DeploymentConfig resolves without LoRA inference flags.
    deployment = DeploymentConfig.create(recipe)
    assert "enable_lora" not in deployment.inference_settings
    assert deployment.trainer_settings["loom"]["parameterization"] == "full"

    bad_clients = _fft_recipe()
    bad_clients.trainer_max_clients_per_instance = 2
    with pytest.raises(ValueError, match="one client per instance"):
        LoomBackendConfig.from_recipe(bad_clients, "/assets/qwen")

    bad_sampler = _fft_recipe()
    bad_sampler.sampler_persistence_concurrency = 2
    with pytest.raises(ValueError, match="sampler_persistence_concurrency"):
        LoomBackendConfig.from_recipe(bad_sampler, "/assets/qwen")

    bad_ckpt = _fft_recipe()
    bad_ckpt.checkpoint_persistence_concurrency = 2
    with pytest.raises(ValueError, match="checkpoint_persistence_concurrency"):
        LoomBackendConfig.from_recipe(bad_ckpt, "/assets/qwen")

    bad_rank = _fft_recipe()
    bad_rank.loom_cfg = {"max_lora_rank": 16}
    with pytest.raises(ValueError, match="does not accept max_lora_rank"):
        LoomBackendConfig.from_recipe(bad_rank, "/assets/qwen")


def test_deployment_apps_routes_loom_fft_to_loom_fft_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = DeploymentConfig.create(_fft_recipe())
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(deployment_apps, "shared_kv", lambda: "store")
    monkeypatch.setattr(
        deployment_apps,
        "volumes_for",
        lambda _: {"/assets": Mock(reload=lambda: None)},
    )
    monkeypatch.setattr(
        deployment_apps,
        "run_engine_with_backend",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    deployment_apps.run_trainer(row, "inst-fft")
    assert calls[0][0] == ("store", "spindle.backends.loom_fft:build_executor")
    assert calls[0][1]["max_models"] == 1


def test_loom_fft_backend_lifecycle_gpu_delta_sync_and_dcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    loom = pytest.importorskip("loom")
    testing = pytest.importorskip("loom._testing")
    attention = pytest.importorskip("loom.kernels.attention._testing")

    # Ensure loom.export.iter_local_weights is importable even on older loom checkouts.
    try:
        import loom.export  # noqa: F401
    except ImportError:
        fake_export = types.ModuleType("loom.export")

        def fake_iter_local_weights(
            model: torch.nn.Module,
            *,
            plan: dict[str, Any] | None = None,
            process_group: object = None,
            **_: object,
        ) -> list[list[tuple[str, torch.Tensor]]]:
            del process_group
            items = [
                (name, param.detach())
                for name, param in model.named_parameters()
                if plan is None or name in plan
            ]
            return [items]

        fake_export.iter_local_weights = fake_iter_local_weights  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "loom.export", fake_export)

    from spindle.backends.loom_fft import LOOM_FFT_CHECKPOINT_FORMAT, LoomFFTBackend

    monkeypatch.delenv("SPINDLE_CHECKPOINT_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)

    # Track mock GpuDeltaSync calls, including a 409 ModeConflictError refresh retry.
    sync_events: list[tuple[str, Any]] = []
    submitted_weights: list[dict[str, torch.Tensor]] = []
    targets = iter(
        [
            StitchFFTControlTarget("https://fft-control", "stale-sid", -1),
            StitchFFTControlTarget("https://fft-control", "fresh-sid", -1),
        ]
    )

    class FakeGpuDeltaSync:
        def __init__(
            self, control_url: str, hf_checkpoint: str, versions_dir: Path, **_: object
        ) -> None:
            self.control_url = control_url
            self.hf_checkpoint = hf_checkpoint
            self.versions_dir = versions_dir
            self.start_id: str | None = None
            self.start_version: int | None = None
            self.head_version: int | None = None
            self.plan: dict[str, dict[str, str]] | None = None
            self.publisher = Mock(
                initialize=lambda: sync_events.append(("initialize", None))
            )

        def attach(
            self,
            start_id: str,
            *,
            start_version: int = -1,
            head_version: int | None = None,
            **_: object,
        ) -> None:
            self.start_id = start_id
            self.start_version = start_version
            self.head_version = start_version if head_version is None else head_version
            sync_events.append(("attach", (start_id, start_version, self.head_version)))

        @contextmanager
        def publish(self, version: int) -> Iterator[object]:
            bucket_map: dict[str, torch.Tensor] = {}

            class _Pub:
                def submit_bucket(
                    self, bucket: Iterable[tuple[str, torch.Tensor]]
                ) -> None:
                    for name, tensor in bucket:
                        bucket_map[name] = tensor.detach().clone()

            yield _Pub()
            sync_events.append(("publish", (version, self.start_id)))
            if self.start_id == "stale-sid":
                raise ModeConflictError("stale start_id", status_code=409)
            submitted_weights.append(bucket_map)
            self.head_version = version

        def close(self) -> None:
            sync_events.append(("close", None))

    config = loom.TrainingConfig(
        microbatch_tokens=6, head_chunk_size=2, activation_checkpointing=None
    )
    spec = ModelSpec("tiny", "full")
    adam = AdamParams(learning_rate=1e-3)
    datum = Datum(
        ModelInput.from_ints([1, 2, 3]),
        {"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]},
    )
    batch = ForwardBatch((ForwardItem("model-a", (datum,)),), "cross_entropy")

    with torch.random.fork_rng(devices=[]), attention.reference_attention():
        torch.manual_seed(17)
        model = testing.build_test_gpt_oss(lora_rank=0)
        with closing(
            LoomFFTBackend(
                model,
                config,
                base_model="tiny",
                checkpoint_dir=tmp_path / "checkpoints",
                hf_checkpoint=str(tmp_path / "base"),
                resolve_control=lambda _: next(targets),
                sync_factory=FakeGpuDeltaSync,
                bulletin_root=str(tmp_path / "bulletin"),
            )
        ) as backend:
            with pytest.raises(ValueError, match="full parameterization"):
                backend.accept_model(
                    "bad", ModelSpec("tiny", "lora", LoraConfig(rank=4))
                )
            backend.accept_model("model-a", spec)
            with pytest.raises(EngineSaturated):
                backend.accept_model("model-b", spec)

            (out,) = backend.forward_backward(batch)
            assert out.metrics["loss:sum"] > 0
            (step_out,) = backend.optim_step(("model-a",), adam)
            assert step_out.metrics["update_successful:mean"] == 1.0
            assert backend.optimizer_step == 1

            # Capture + publish sampler snapshot -> triggers 409 refresh retry & streams weights.
            pub = backend.capture_sampler_snapshot("model-a", "cap-1", 1)
            assert pub.publish_version == 1
            assert pub.optimizer_step == 1
            backend.publish_sampler_snapshot("cap-1")
            assert ("attach", ("stale-sid", -1, -1)) in sync_events
            assert ("attach", ("fresh-sid", -1, -1)) in sync_events
            assert len(submitted_weights) == 1
            assert len(submitted_weights[0]) > 0

            # DCP checkpoint save + restore with optimizer state.
            backend.capture_checkpoint(
                "model-a", "snap-1", destination="step-1", include_optimizer=True
            )
            uri = backend.persist_checkpoint("snap-1", "step-1")
            meta = json.loads((Path(uri) / "metadata.json").read_text())
            assert meta["checkpoint_format"] == LOOM_FFT_CHECKPOINT_FORMAT
            assert meta["optimizer_step"] == 1
            assert meta["has_optimizer"] is True

            # Take another step, then restore step-1 and verify weights & step match!
            before_step2 = {
                k: v.detach().clone()
                for k, v in backend.trainer.model.named_parameters()
            }
            backend.forward_backward(batch)
            backend.optim_step(("model-a",), adam)
            assert backend.optimizer_step == 2

            backend.load_checkpoint("model-a", uri, restore_optimizer=True)
            assert backend.optimizer_step == 1
            for name, param in backend.trainer.model.named_parameters():
                torch.testing.assert_close(param.detach(), before_step2[name])

            # Unload resets model slot cleanly.
            backend.unload_model("model-a")
            assert backend.model_id is None
