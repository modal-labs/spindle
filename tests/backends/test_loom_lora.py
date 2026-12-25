"""The tiny GPT-OSS fixture requires a Loom source checkout."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file
from stitch.types import VersionRef
from tinker import AdamParams, Datum, LoraConfig, ModelInput, TensorData

from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec
from spindle.backends.loom_config import LoomBackendConfig
from spindle.backends.loom_hf_checkpoint import peft_tensors
from spindle.deployments import DeploymentConfig, config_path, load
from spindle.errors import BackendFailed, EngineSaturated
from spindle.inference.bulletin import SnapshotBulletin

loom = pytest.importorskip("loom")

from loom.loss import ChunkLossFn  # noqa: E402

from spindle.backends.loom_lora import LoomBackend, _build_model  # noqa: E402

SPEC = ModelSpec("tiny", "lora", LoraConfig(rank=4, seed=4))
ADAM = AdamParams(learning_rate=1e-3)


def test_glm54_uses_the_released_loom_preset(tmp_path: Path) -> None:
    presets = pytest.importorskip("loom.models").PRESETS
    if "glm-5.4" not in presets:
        pytest.skip("Requires the GLM-5.4 Loom image")
    recipe = load(config_path("glm54-lora-256k-loom"))
    spec = LoomBackendConfig.from_recipe(recipe, str(tmp_path))
    with torch.device("meta"):
        model = _build_model(
            spec, loom.Parallelism(), torch.device("meta"), expert_weights=None
        )
    assert presets["glm-5.4"].revision == spec.weights_revision
    assert model.config.expert_dtype == "mxfp8"
    assert model.max_lora_config.train_mlp
    assert not model.max_lora_config.train_unembed


@pytest.mark.parametrize(
    "name,train_mlp,train_unembed",
    [
        ("deepseek-v41-flash-1214-lora-128k-loom", True, False),
        ("inkling2-small-lora-128k-loom", False, True),
        ("qwen4-35b-a3b-lora-64k-loom", True, True),
    ],
)
def test_long_context_adapter_layout(
    tmp_path: Path, name: str, train_mlp: bool, train_unembed: bool
) -> None:
    adapters = pytest.importorskip("loom.adapters")
    presets = pytest.importorskip("loom.models").PRESETS
    deployment = DeploymentConfig.create(load(config_path(name)))
    spec = LoomBackendConfig.from_recipe(deployment.recipe, str(tmp_path))
    assert presets[spec.preset].revision == spec.weights_revision
    with torch.device("meta"):
        model = _build_model(
            spec, loom.Parallelism(), torch.device("meta"), expert_weights=None
        )
        adapter = loom.LoRAConfig(4, train_mlp=train_mlp, train_unembed=train_unembed)
        adapters.set_adapter_layout(
            model, (adapter,) + (None,) * (spec.num_adapters - 1)
        )
    active = {
        path
        for path, module in model.named_modules()
        if hasattr(module, "adapter_for_slot") and module.adapter_for_slot(0).rank
    }
    targets = {path.rsplit(".", 1)[-1] for path in active}
    if not train_unembed:
        assert targets == {"wq_a", "wkv", "wq_b", "wo_b", "w1", "w2", "w3"}
        assert all(".attn." in key or ".ffn.shared_experts." in key for key in active)
    elif not train_mlp:
        assert targets == {
            "wq_du",
            "wr_du",
            "gate_attn",
            "wk_dv",
            "wv_dv",
            "wo_ud",
            "unembed",
        }
    else:
        assert {"in_proj_qkv", "lm_head", "q_proj"} <= targets
        assert any(".experts." in key for key in active)


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LoomBackend]:
    testing = pytest.importorskip("loom._testing")
    attention = pytest.importorskip("loom.kernels.attention._testing")
    monkeypatch.delenv("SPINDLE_CHECKPOINT_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(tmp_path / "bulletin"))
    config = loom.TrainingConfig(
        microbatch_tokens=6, head_chunk_size=2, activation_checkpointing=None
    )
    mount = tmp_path / "checkpoints"
    volume = tmp_path / "volume"
    volume.mkdir()
    mount.symlink_to(volume, target_is_directory=True)
    with torch.random.fork_rng(devices=[]), attention.reference_attention():
        torch.manual_seed(17)
        model = testing.build_test_gpt_oss(num_adapters=2, max_lora_rank=4)
        with closing(
            LoomBackend(model, config, base_model="tiny", checkpoint_dir=mount)
        ) as trainer:
            trainer.accept_model("a", SPEC)
            yield trainer


def _replica_worker(rank: int, root: Path) -> None:
    testing = pytest.importorskip("loom._testing")
    attention = pytest.importorskip("loom.kernels.attention._testing")

    def item(model: str, lengths: tuple[int, ...]) -> ForwardItem:
        return ForwardItem(
            model,
            tuple(
                Datum(
                    ModelInput.from_ints(list(range(1, n + 1))),
                    {"target_tokens": list(range(2, n + 2)), "weights": [1.0] * n},
                )
                for n in lengths
            ),
        )

    def run(world: int, cp: int = 1) -> list[float]:
        torch.manual_seed(17)
        model = testing.build_test_gpt_oss(num_adapters=2, max_lora_rank=4)
        config = loom.TrainingConfig(
            parallelism=loom.Parallelism(num_gpus=world, cp=cp),
            microbatch_tokens=8,
            head_chunk_size=2,
            activation_checkpointing=None,
        )
        with closing(
            LoomBackend(
                model,
                config,
                base_model="tiny",
                checkpoint_dir=root,
                command_group=torch.distributed.group.WORLD if world > 1 else None,
            )
        ) as backend:
            backend.accept_model("a", SPEC)
            backend.accept_model("b", SPEC)
            scores = []
            for items in ((item("b", (3,)), item("a", (6, 2, 4))), (item("a", (5,)),)):
                batch = ForwardBatch(items, "cross_entropy")
                for output in backend.forward_backward(batch):
                    for row in output.loss_fn_outputs:
                        scores.extend(row["logprobs"].data)
                for update in backend.optim_step(
                    tuple(i.model_id for i in items), ADAM
                ):
                    scores.append(update.metrics["grad_norm:mean"])
                for output in backend.forward_backward(
                    replace(batch, forward_only=True)
                ):
                    scores.append(output.metrics["loss:sum"])
            return scores

    with attention.reference_attention():
        serial = run(1)
        torch.distributed.init_process_group(
            "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2
        )
        try:
            for cp in (1, 2):
                assert run(2, cp) == pytest.approx(serial, rel=1e-4, abs=1e-5)
        finally:
            torch.distributed.destroy_process_group()


def test_data_and_context_parallel_batches_match_serial(
    tmp_path: Path,
) -> None:
    pytest.importorskip("loom._testing").run_cpu_workers(_replica_worker, tmp_path)


def _restore_worker(rank: int, root: Path) -> None:
    testing = pytest.importorskip("loom._testing")
    torch.distributed.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        config = loom.TrainingConfig(
            parallelism=loom.Parallelism(num_gpus=2, cp=2, ep=2),
            microbatch_tokens=8,
            head_chunk_size=2,
        )
        with (
            testing.reference_ep(),
            closing(
                LoomBackend(
                    testing.build_test_gpt_oss(max_lora_rank=4, num_adapters=2),
                    config,
                    base_model="tiny",
                    checkpoint_dir=root,
                    command_group=torch.distributed.group.WORLD,
                )
            ) as backend,
        ):
            backend.accept_model("a", SPEC)
            snapshot = backend.trainer.capture_adapter(slot=0)
            target = root / "step" / "a"

            def refresh() -> None:
                assert rank == 0 and snapshot is not None
                weights = peft_tensors(snapshot.weights)
                if not target.exists():
                    target.mkdir(parents=True)
                    # Only rank 1 owns the corrupt expert.
                    key = next(
                        k for k, v in weights.items() if v.ndim == 3 and v.size(0) == 4
                    )
                    weights[key] = weights[key].clone()
                    weights[key][-1].fill_(float("nan"))
                save_file(weights, target / "adapter_model.safetensors")

            backend.snapshots.volume = Mock(reload=refresh)
            message = "Nonfinite" if rank else "could not agree"
            with pytest.raises(ValueError, match=message):
                backend.load_checkpoint("a", str(target))
            backend.load_checkpoint("a", str(target))
    finally:
        torch.distributed.destroy_process_group()


def test_shared_mount_refresh_and_retry_after_invalid_expert(tmp_path: Path) -> None:
    pytest.importorskip("loom._testing").run_cpu_workers(_restore_worker, tmp_path)


def test_multi_target_loss_and_masked_step(backend: LoomBackend) -> None:
    targets = [7, 7, loom.IGNORE_INDEX, *range(256)]

    def batch(weight: float) -> ForwardBatch:
        shape = [1, len(targets)]
        datum = Datum(
            ModelInput.from_ints([1]),
            {
                "target_tokens": TensorData(targets, "int64", shape),
                "weights": TensorData([weight] * len(targets), "float32", shape),
            },
        )
        return ForwardBatch((ForwardItem("a", (datum,)),), "cross_entropy")

    (output,) = backend.forward_backward(batch(0.5))
    scores = output.loss_fn_outputs[0]["logprobs"]
    assert scores.shape == [1, len(targets)]
    assert scores.data[0] == scores.data[1] < 0
    assert scores.data[2] == 0
    assert output.metrics["loss:sum"] == pytest.approx(-0.5 * sum(scores.data))
    backend.optim_step(("a",), ADAM)

    masked = batch(0.0)
    (before,) = backend.forward_backward(masked)
    (step,) = backend.optim_step(("a",), ADAM)
    (after,) = backend.forward_backward(replace(masked, forward_only=True))
    assert step.metrics["update_successful:mean"] == 0.0
    assert backend.adapters["a"].step == 1
    assert (
        before.loss_fn_outputs[0]["logprobs"].data
        == after.loss_fn_outputs[0]["logprobs"].data
    )


def test_policy_update_isolates_slots_and_resumes(
    backend: LoomBackend, tmp_path: Path
) -> None:
    backend.accept_model("b", SPEC)
    with pytest.raises(EngineSaturated):
        backend.accept_model("c", SPEC)
    datum = Datum(
        ModelInput.from_ints([1, 7, 13]),
        {
            "target_tokens": [7, 13, 2],
            "logprobs": [-1000.0, -1000.0, -6.0],
            "advantages": [0.0, 0.0, 1.0],
        },
    )
    a, b = ForwardItem("a", (datum, datum)), ForwardItem("b", (datum,))
    batch = ForwardBatch((b, a), "importance_sampling")
    probe = replace(batch, forward_only=True)
    old_b, old_a = backend.forward_backward(batch)
    logp = old_b.loss_fn_outputs[0]["logprobs"].data[-1]
    assert old_b.metrics["loss:sum"] == pytest.approx(-math.exp(logp + 6.0))
    assert old_a.metrics["loss:sum"] == pytest.approx(2 * old_b.metrics["loss:sum"])
    backend.optim_step(("a",), ADAM)
    new_b, new_a = backend.forward_backward(probe)
    assert new_b.metrics == old_b.metrics
    assert new_a.metrics["loss:sum"] < old_a.metrics["loss:sum"] < 0

    backend.capture_checkpoint("a", "one", destination="step", include_optimizer=True)
    uri = backend.persist_checkpoint("one", "step")
    assert Path(uri) == tmp_path / "checkpoints/step/a"

    def next_update() -> list[list[float]]:
        backend.forward_backward(batch)
        (step,) = backend.optim_step(("a",), ADAM)
        assert step.metrics and 0 < step.metrics["grad_norm:mean"] < math.inf
        _, updated = backend.forward_backward(probe)
        return [row["logprobs"].data for row in updated.loss_fn_outputs]

    expected = next_update()
    backend.load_checkpoint("a", uri, restore_optimizer=True)
    assert next_update() == expected


def test_glm_rounding_survives_restore_in_another_slot(
    backend: LoomBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend.preset = "glm-5.4"
    backend.unload_model("a")
    backend.accept_model("a", SPEC)
    seen: list[int | None] = []
    target_slot = 0
    backward = backend.trainer.forward_backward

    def record(
        batch: loom.Microbatch, *, chunk_loss_fn: ChunkLossFn
    ) -> loom.MicrobatchResult:
        assert batch.adapter_slots is not None
        if target_slot in batch.adapter_slots:
            seen.append(batch.sr_seed)
        return backward(batch, chunk_loss_fn=chunk_loss_fn)

    monkeypatch.setattr(backend.trainer, "forward_backward", record)
    datum = Datum(
        ModelInput.from_ints([1, 2, 3, 4]),
        {"target_tokens": [2, 3, 4, 5], "weights": [1.0] * 4},
    )

    def update(model_id: str) -> list[int | None]:
        nonlocal target_slot
        seen.clear()
        target_slot = backend.adapters[model_id].slot
        items = (ForwardItem(model_id, (datum, datum)),)
        if model_id == "b":
            items = (ForwardItem("a", (datum,)), *items)
        batch = ForwardBatch(items, "cross_entropy")
        backend.forward_backward(batch)
        backend.forward_backward(replace(batch, forward_only=True))
        backend.forward_backward(batch)
        backend.optim_step((model_id,), ADAM)
        return seen.copy()

    first = update("a")
    backend.capture_checkpoint("a", "one", destination="step", include_optimizer=True)
    uri = backend.persist_checkpoint("one", "step")
    uninterrupted = update("a")
    backend.accept_model("b", SPEC)
    backend.load_checkpoint("b", uri, restore_optimizer=True)
    assert update("b") == uninterrupted
    assert None not in first + uninterrupted
    assert len(set(first + uninterrupted)) == 8


def test_sampler_export_survives_unload(backend: LoomBackend, tmp_path: Path) -> None:
    backend.capture_sampler_snapshot("a", "capture", 7)
    backend.unload_model("a")
    backend.publish_sampler_snapshot("capture")
    path = SnapshotBulletin(tmp_path / "bulletin").resolve(VersionRef("a", 7))
    weights = load_file(path / "adapter_model.safetensors")
    prefix = "base_model.model.model.layers.0.mlp.experts.gate_proj"
    assert weights[f"{prefix}.lora_A.weight"].shape == (1, 4, 64)
    assert weights[f"{prefix}.lora_B.weight"].shape == (4, 64, 4)


def test_partial_failure_fences_trainer(
    backend: LoomBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(backend.trainer, "add_adapter", fail)
    with pytest.raises(BackendFailed, match="out of memory"):
        backend.accept_model("b", SPEC)
    with pytest.raises(BackendFailed, match="restore"):
        backend.unload_model("b")


@pytest.mark.parametrize(
    ("loss_fn", "loss_config"),
    [
        ("mis", {"sampling_temperature": 1.0, "mis_low": 0.2, "mis_high": 5.0}),
        ("score_centered", {"sampling_temperature": 1.0}),
        ("score_centered_tis", {"sampling_temperature": 1.0, "tis_clip": 2.0}),
        (
            "score_centered_tis",
            {"sampling_temperature": 1.0, "tis_clip": 2.0, "head_tail": 1.0},
        ),
        (
            "score_centered_mis",
            {
                "sampling_temperature": 1.0,
                "mis_low": 0.2,
                "mis_high": 5.0,
                "head_tail": 1.0,
            },
        ),
    ],
)
def test_score_centering_and_replay_losses_update_loom(
    backend: LoomBackend, loss_fn: str, loss_config: dict[str, float]
) -> None:
    head_tail = bool(loss_config.get("head_tail"))
    # Position 0-1 are prompt (weight 0, empty support); position 2 has 2-token support.
    logq = (
        [math.log(0.4), math.log(0.3)] if head_tail else [math.log(0.6), math.log(0.4)]
    )
    inputs: dict[str, object] = {
        "target_tokens": [7, 13, 2],
        "weights": [0.0, 0.0, 1.0],
        "logprobs": [0.0, 0.0, logq[0]],
        "advantages": [0.0, 0.0, 1.0],
        "sampling_mask_ids": TensorData([2, 5], "int64", [2]),
        "sampling_mask_offsets": TensorData([0, 0, 0, 2], "int64", [4]),
    }
    if loss_fn != "mis":
        inputs["sampling_mask_logprobs"] = TensorData(logq, "float32", [2])
    datum = Datum(ModelInput.from_ints([1, 7, 13]), inputs)
    batch = ForwardBatch((ForwardItem("a", (datum,)),), loss_fn, loss_config)

    (out,) = backend.forward_backward(batch)
    assert out.metrics["tokens:sum"] == 1.0
    assert "entropy:mean" in out.metrics
    if loss_fn != "mis":
        assert "sampler_trainer_kl:mean" in out.metrics
    if head_tail:
        assert "sc_train_head_mass:mean" in out.metrics
        assert "sc_rollout_head_mass:mean" in out.metrics
        assert "sc_tail_ratio:mean" in out.metrics
    # Verify exact numerical parity against independent forward-only scoring on the same batch.
    (probe,) = backend.forward_backward(replace(batch, forward_only=True))
    assert probe.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
        out.loss_fn_outputs[0]["logprobs"].data
    )
    assert probe.metrics["loss:sum"] == pytest.approx(out.metrics["loss:sum"])
    (step,) = backend.optim_step(("a",), ADAM)
    assert step.metrics["update_successful:mean"] == 1.0
    assert step.metrics["grad_norm:mean"] > 0.0


def test_invalid_optimizer_restore_preserves_live_slot(backend: LoomBackend) -> None:
    backend.capture_checkpoint("a", "snap", destination="fresh", include_optimizer=True)
    uri = backend.persist_checkpoint("snap", "fresh")
    path = Path(uri) / "optimizer.safetensors"
    saved = load_file(path)
    key = next(k for k in saved if k.endswith(".exp_avg"))
    datum = Datum(ModelInput.from_ints([1]), {"target_tokens": [7], "weights": [1.0]})
    backend.forward_backward(
        ForwardBatch((ForwardItem("a", (datum,)),), "cross_entropy")
    )
    backend.optim_step(("a",), ADAM)
    before = backend.trainer.capture_adapter(slot=0, optimizer_state=True)
    for field, message in (
        ("step", "missing optimizer step"),
        (key, "Optimizer state keys differ"),
    ):
        save_file({k: v for k, v in saved.items() if k != field}, path)
        with pytest.raises(ValueError, match=message):
            backend.load_checkpoint("a", uri, restore_optimizer=True)
    after = backend.trainer.capture_adapter(slot=0, optimizer_state=True)
    assert before is not None and after is not None
    assert backend.adapters["a"].step == 1
    torch.testing.assert_close(after.weights, before.weights, rtol=0, atol=0)
    torch.testing.assert_close(
        after.optimizer_state, before.optimizer_state, rtol=0, atol=0
    )


def test_universal_peft_checkpoint_restores_across_max_lora_rank(
    backend: LoomBackend, tmp_path: Path
) -> None:
    testing = pytest.importorskip("loom._testing")
    datum = Datum(
        ModelInput.from_ints([1, 7, 13]),
        {"target_tokens": [7, 13, 2], "weights": [1.0, 1.0, 1.0]},
    )
    batch = ForwardBatch((ForwardItem("a", (datum,)),), "cross_entropy")
    backend.forward_backward(batch)
    backend.optim_step(("a",), ADAM)
    backend.capture_checkpoint("a", "snap", destination="step1", include_optimizer=True)
    uri = backend.persist_checkpoint("snap", "step1")
    assert (Path(uri) / "adapter_model.safetensors").is_file()
    assert (Path(uri) / "optimizer.safetensors").is_file()
    meta = json.loads((Path(uri) / "metadata.json").read_text())
    assert meta["checkpoint_format"] == "hf_peft_lora_v2"

    probe = replace(batch, forward_only=True)
    (expected_before,) = backend.forward_backward(probe)
    backend.forward_backward(batch)
    backend.optim_step(("a",), ADAM)
    (expected_after,) = backend.forward_backward(probe)

    # Restore rank-4 checkpoint into a fresh trainer with larger max_lora_rank=8.
    config = loom.TrainingConfig(
        microbatch_tokens=6, head_chunk_size=2, activation_checkpointing=None
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        larger = testing.build_test_gpt_oss(num_adapters=2, max_lora_rank=8)
        with closing(
            LoomBackend(
                larger,
                config,
                base_model="tiny",
                checkpoint_dir=tmp_path / "checkpoints",
            )
        ) as restored:
            restored.accept_model("a", SPEC)
            restored.load_checkpoint("a", uri, restore_optimizer=True)
            (actual_before,) = restored.forward_backward(probe)
            assert actual_before.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
                expected_before.loss_fn_outputs[0]["logprobs"].data
            )
            restored.forward_backward(batch)
            restored.optim_step(("a",), ADAM)
            (actual_after,) = restored.forward_backward(probe)
            assert actual_after.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
                expected_after.loss_fn_outputs[0]["logprobs"].data
            )


def test_custom_checkpoint_rejects_other_architectures(tmp_path: Path) -> None:
    recipe = load(config_path("qwen35-0-8b-lora-32k-loom"))
    recipe.model = "example/custom"
    recipe.weights_revision = "a" * 40
    spec = LoomBackendConfig.from_recipe(recipe, str(tmp_path))
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}')
    with pytest.raises(ValueError, match="qwen3_5_text"):
        _build_model(spec, loom.Parallelism(), torch.device("cpu"), expert_weights=None)


@pytest.mark.parametrize("sharded", [False, True])
def test_flat_qwen35_expanded_vocab(tmp_path: Path, sharded: bool) -> None:
    transformers = pytest.importorskip("transformers")
    adapters = pytest.importorskip("loom.adapters")
    config = transformers.Qwen3_5TextConfig(
        vocab_size=252416,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=True,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    )
    reference = transformers.Qwen3_5ForCausalLM(config)
    reference.save_pretrained(tmp_path, max_shard_size="10MB" if sharded else "1GB")
    recipe = load(config_path("qwen35-0-8b-lora-32k-loom"))
    recipe.model = "example/custom-text"
    recipe.weights_revision = "a" * 40
    recipe.loom_cfg["max_lora_rank"] = 4
    recipe.trainer_max_clients_per_instance = 1
    spec = LoomBackendConfig.from_recipe(recipe, str(tmp_path))
    model = _build_model(
        spec, loom.Parallelism(), torch.device("cpu"), expert_weights=None
    )
    assert model.vocab_size == 252416
    assert model.lm_head.weight is model.backbone.embed_tokens.weight
    torch.testing.assert_close(
        model.lm_head.weight[-1], reference.model.embed_tokens.weight[-1].bfloat16()
    )
    adapters.set_adapter_layout(model, (loom.LoRAConfig(4),))
    assert model.lm_head.lora_B.weight.shape == (252416, 4)
    assert "model.layers.0.linear_attn.in_proj_qkv.lora_A.weight" in model.state_dict()
