import asyncio
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import modal
import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from tinker import AdamParams, Datum, LoraConfig, ModelInput, TensorData

from spindle.backends import ForwardBatch, ForwardItem, ModelSpec, miles_lora
from spindle.backends.deployment import backend_config
from spindle.backends.miles_config import (
    MilesBackendConfig,
    lora_target_flags,
    parse_backend_config,
)
from spindle.backends.miles_lora import (
    MilesCommandBackend,
    _adam_parameters,
    _install_capture,
)
from spindle.backends.miles_runtime.data import _datum_row, pad_slot_rows, prepare_batch
from spindle.configuration import BaseConfig
from spindle.control_plane.service import ControlPlane
from spindle.deployments import DeploymentConfig
from spindle.errors import BackendFailed, RequestRejected
from spindle.providers.modal.checkpoint_storage import ModalCheckpointStorage


class FakeMilesRuntime:
    supports_seed = True
    supports_async_checkpoint = False
    revision = "a" * 40
    checkpoint_format = "miles_torch_dist"
    images = None

    def __init__(self) -> None:
        self.calls = []
        self.closed = False

    def load_slot(
        self,
        slot,
        rank,
        alpha,
        *,
        checkpoint=None,
        restore_optimizer=True,
        seed=None,
    ):
        self.last_seed = seed
        self.calls.append(
            ("load_slot", slot, rank, alpha, checkpoint, restore_optimizer)
        )

    def unload_slot(self, slot):
        self.calls.append(("unload_slot", slot))

    def forward_backward(
        self,
        slot_rows,
        *,
        loss_fn,
        loss_fn_config,
        forward_only,
    ):
        self.last_slot_rows = tuple(
            (
                slot,
                {
                    key: getattr(value, "tolist", lambda value=value: value)()
                    for key, value in row.items()
                },
            )
            for slot, row in slot_rows
        )
        self.calls.append(
            (
                "forward_backward",
                tuple(slot for slot, _ in slot_rows),
                loss_fn,
                loss_fn_config,
                forward_only,
            )
        )
        return [
            {
                "loss": float(slot + 1),
                "logprobs": [-float(slot + 1)] * row["target_len"],
            }
            for slot, row in slot_rows
        ]

    def optim_step(self, adam_params_by_slot):
        self.calls.append(("optim_step", adam_params_by_slot))
        return {slot: {"grad_norm": slot + 0.5} for slot in adam_params_by_slot}

    def save_slot(self, slot, path, *, include_optimizer=True):
        self.calls.append(("save_slot", slot, path))
        destination = Path(path)
        destination.mkdir(parents=True)
        (destination / "adapter_megatron_tp0_pp0.pt").write_bytes(b"weights")
        (destination / "metadata.json").write_text('{"sharded_backend": "torch_dist"}')
        if include_optimizer:
            (destination / "optim_rank0.pt").write_bytes(b"optimizer")

    def export_slot_peft(self, **kwargs):
        self.calls.append(("export_slot_peft", kwargs))
        destination = Path(kwargs["path"])
        destination.mkdir(parents=True)
        save_file(
            {
                "base_model.model.q_proj.lora_A.weight": torch.ones(
                    2, 4, dtype=torch.bfloat16
                )
            },
            str(destination / "adapter_model.safetensors"),
        )
        (destination / "adapter_config.json").write_text('{"r": 2}', encoding="utf-8")

    def torch_profile_start(self):
        self.calls.append(("torch_profile_start",))

    def torch_profile_stop(self, output_dir):
        self.calls.append(("torch_profile_stop", output_dir))
        return [{"trace": f"{output_dir}/rank0.trace.json.gz"}]

    def torch_profile_wait(self):
        self.calls.append(("torch_profile_wait",))

    def close(self):
        self.closed = True


def _config(**overrides) -> MilesBackendConfig:
    values = {
        "hf_checkpoint": "/models/qwen",
        "model_type": "qwen3-4B",
        "actor_num_gpus_per_node": 2,
        "tensor_model_parallel_size": 2,
        "max_lora_slots": 2,
    }
    values.update(overrides)
    return MilesBackendConfig(**values)


def _spec(rank=8) -> ModelSpec:
    return ModelSpec(
        base_model="Qwen/Qwen3-4B",
        parameterization="lora",
        lora_config=LoraConfig(rank=rank),
    )


def _datum(tokens, final_token) -> Datum:
    targets = [*tokens[1:], final_token]
    return Datum(
        ModelInput.from_ints(tokens),
        {
            "target_tokens": TensorData(
                data=targets,
                dtype="int64",
                shape=[len(targets)],
            ),
            "weights": TensorData(
                data=[1.0] * len(targets),
                dtype="float32",
                shape=[len(targets)],
            ),
        },
    )


def _backend(tmp_path, runtime=None, **overrides) -> MilesCommandBackend:
    return MilesCommandBackend(
        _config(**overrides),
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=runtime or FakeMilesRuntime(),
    )


def test_config_translates_stable_fields_to_miles_arguments() -> None:
    config, checkpoint_dir, capture_dir = parse_backend_config(
        {
            "miles": {
                "hf_checkpoint": "/models/qwen",
                "model_type": "qwen3-4B",
                "actor_num_gpus_per_node": 4,
                "tensor_model_parallel_size": 4,
                "expert_model_parallel_size": 2,
                "max_lora_slots": 4,
                "extra_args": ["--recompute-granularity", "full"],
            },
            "checkpoint_dir": "/checkpoints",
        }
    )

    assert config.world_size == 4
    assert config.data_parallel_size == 1
    assert config.peft_target_modules == (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    )
    arguments = config.miles_arguments()
    assert arguments[arguments.index("--multi-lora-n-adapters") + 1] == "4"
    assert "--debug-train-only" in arguments
    assert arguments[-2:] == ["--recompute-granularity", "full"]
    assert checkpoint_dir == Path("/checkpoints")
    assert capture_dir == Path("/tmp/spindle-miles-captures")


def test_config_static_micro_batches_replace_dynamic_batching() -> None:
    arguments = _config(dynamic_batch_size=False).miles_arguments()

    assert "--use-dynamic-batch-size" not in arguments
    assert "--max-tokens-per-gpu" not in arguments
    assert arguments[arguments.index("--micro-batch-size") + 1] == "1"
    assert "--use-dynamic-batch-size" in _config().miles_arguments()


def test_config_points_reference_load_at_the_hf_checkpoint() -> None:
    arguments = _config().miles_arguments()

    assert (
        arguments[arguments.index("--ref-load") + 1]
        == arguments[arguments.index("--hf-checkpoint") + 1]
    )


@pytest.mark.parametrize("lora_type", ["lora", "canonical_lora"])
def test_config_exports_lora_through_the_raw_converter(lora_type) -> None:
    config, _, _ = parse_backend_config(
        json.loads(
            _config(megatron_to_hf_mode="raw", lora_type=lora_type).model_dump_json()
        )
    )

    arguments = config.miles_arguments()
    assert arguments[arguments.index("--megatron-to-hf-mode") + 1] == "raw"
    assert "--multi-lora-n-adapters" in arguments
    assert arguments[arguments.index("--lora-type") + 1] == lora_type
    with pytest.raises(ValueError, match="megatron_to_hf_mode"):
        _config(megatron_to_hf_mode="direct")


def test_config_wildcard_targets_serve_by_module_suffix() -> None:
    targets = (
        "layers.*.attn.wq_a",
        "layers.*.attn.wkv",
        "layers.*.attn.wq_b",
        "layers.*.attn.wo_b",
        "layers.*.ffn.shared_experts.w1",
        "layers.*.ffn.shared_experts.w2",
        "layers.*.ffn.shared_experts.w3",
    )
    config = _config(target_modules=targets)

    assert config.peft_target_modules == (
        "attn.wq_a",
        "attn.wkv",
        "attn.wq_b",
        "attn.wo_b",
        "ffn.shared_experts.w1",
        "ffn.shared_experts.w2",
        "ffn.shared_experts.w3",
    )
    arguments = config.miles_arguments()
    assert arguments[arguments.index("--target-modules") + 1] == ",".join(targets)
    assert lora_target_flags(targets) == (True, True, False)


def test_config_context_parallel_topology() -> None:
    config = _config(
        actor_num_gpus_per_node=8,
        tensor_model_parallel_size=4,
        context_parallel_size=2,
    )

    assert config.data_parallel_size == 1
    arguments = config.miles_arguments()
    assert arguments[arguments.index("--context-parallel-size") + 1] == "2"


def test_config_multi_node_topology() -> None:
    config = _config(
        actor_num_gpus_per_node=8,
        actor_num_nodes=3,
        tensor_model_parallel_size=8,
        context_parallel_size=3,
    )

    assert config.world_size == 24
    assert config.data_parallel_size == 1
    arguments = config.miles_arguments()
    assert arguments[arguments.index("--actor-num-nodes") + 1] == "3"
    assert arguments[arguments.index("--actor-num-gpus-per-node") + 1] == "8"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "actor_num_nodes": 2,
                "actor_num_gpus_per_node": 8,
                "tensor_model_parallel_size": 16,
            },
            "must evenly divide",
        ),
        (
            {
                "actor_num_nodes": 3,
                "actor_num_gpus_per_node": 8,
                "tensor_model_parallel_size": 6,
                "context_parallel_size": 2,
            },
            "must evenly divide",
        ),
        (
            {
                "actor_num_gpus_per_node": 8,
                "tensor_model_parallel_size": 4,
                "context_parallel_size": 4,
            },
            "must be a multiple",
        ),
        (
            {"actor_num_gpus_per_node": 4, "tensor_model_parallel_size": 3},
            "must be a multiple",
        ),
        ({"actor_num_gpus_per_node": True}, "actor_num_gpus_per_node"),
        ({"actor_num_nodes": "2"}, "actor_num_nodes"),
        ({"max_lora_slots": 0}, "max_lora_slots"),
        ({"hf_checkpoint": ""}, "hf_checkpoint"),
        ({"model_type": ""}, "native architecture options"),
        ({"target_modules": []}, "target_modules"),
        ({"target_modules": [""]}, "target_modules"),
        ({"default_lora_alpha": 1.5}, "positive integer"),
        ({"default_lora_alpha": 0}, "default_lora_alpha"),
        ({"lora_dropout": -0.1}, "lora_dropout"),
        ({"lora_dropout": 1}, "lora_dropout"),
        ({"unknown_option": True}, "unknown_option"),
    ],
)
def test_config_rejects_invalid_settings_at_construction(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_config_json_round_trip() -> None:
    config = _config(
        model_type="",
        cli_options={"num_layers": 4},
        target_modules=["linear_qkv", "linear_proj"],
        extra_args=["--seq-length", "4096"],
        default_lora_alpha=32.0,
    )
    parsed, _, _ = parse_backend_config(
        json.loads(json.dumps({"miles": config.model_dump()}))
    )

    assert parsed == config
    assert parsed.miles_arguments() == config.miles_arguments()
    with pytest.raises(ValueError, match="frozen"):
        parsed.max_lora_rank = 64


def test_default_unembed_request_is_frozen_without_an_unembed_target(tmp_path) -> None:
    backend = MilesCommandBackend(
        _config(
            target_modules=("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2")
        ),
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=FakeMilesRuntime(),
    )
    stock = ModelSpec(
        base_model="Qwen/Qwen3-4B",
        parameterization="lora",
        lora_config=LoraConfig(rank=8, train_unembed=True),
    )
    backend.accept_model("model-a", stock)
    assert backend.jobs["model-a"].train_unembed is False
    backend.accept_model("model-a", stock)

    targeted = _backend(tmp_path)
    targeted.accept_model("model-a", stock)
    assert targeted.jobs["model-a"].train_unembed is True

    no_mlp = ModelSpec(
        base_model="Qwen/Qwen3-4B",
        parameterization="lora",
        lora_config=LoraConfig(rank=8, train_mlp=False),
    )
    with pytest.raises(ValueError, match="create the model with matching settings"):
        backend.accept_model("model-b", no_mlp)


def test_bad_datum_is_rejected_before_the_trainer_runs(tmp_path) -> None:
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    backend.accept_model("model-a", _spec())
    backend.accept_model("model-b", _spec())
    calls = list(runtime.calls)
    mismatched = _datum([4, 5], 6)
    mismatched.loss_fn_inputs["target_tokens"] = TensorData(
        data=[5], dtype="int64", shape=[1]
    )

    with pytest.raises(RequestRejected, match="does not match model_input length"):
        backend.forward_backward(
            ForwardBatch(
                items=(
                    ForwardItem("model-a", (_datum([1, 2, 3], 4),)),
                    ForwardItem("model-b", (mismatched,)),
                ),
                loss_fn="cross_entropy",
            )
        )

    assert runtime.calls == calls


def test_backend_routes_batches_and_preserves_per_model_state(tmp_path) -> None:
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    backend.accept_model("model-a", _spec())
    backend.accept_model("model-b", _spec())

    batch = ForwardBatch(
        items=(
            ForwardItem("model-b", (_datum([4, 5], 6),)),
            ForwardItem("model-a", (_datum([1, 2, 3], 4),)),
        ),
        loss_fn="cross_entropy",
    )
    outputs = backend.forward_backward(batch)

    assert runtime.calls[-1][0:3] == (
        "forward_backward",
        (0, 1),
        "cross_entropy",
    )
    assert outputs[0].loss_fn_outputs[0]["logprobs"].data == [-2.0, -2.0]
    assert outputs[1].loss_fn_outputs[0]["logprobs"].data == [-1.0, -1.0, -1.0]
    assert backend.jobs["model-a"].accumulating
    assert backend.jobs["model-b"].accumulating

    (result,) = backend.optim_step(
        ("model-a",),
        AdamParams(learning_rate=2e-4),
    )
    assert result.metrics["grad_norm:mean"] == 0.5
    assert not backend.jobs["model-a"].accumulating
    assert backend.jobs["model-b"].accumulating
    assert backend.jobs["model-a"].optimizer_step == 1

    backend.accept_model("model-a", _spec())
    backend.unload_model("model-a")
    backend.unload_model("model-a")
    assert backend.job_to_slot == {"model-b": 1}
    assert 0 in backend.free_slots


def test_pad_slot_rows_adds_zero_weight_rows() -> None:
    rows = tuple((0, {"tokens": [1, 2], "target_len": 1}) for _ in range(11))
    padded = pad_slot_rows(rows, 2)
    assert len(padded) == 12
    assert padded[-1] == (
        0,
        {"tokens": [1, 2], "target_len": 1, "target_tokens": [2], "padding": True},
    )

    rows = tuple((0, {"tokens": [1, 2], "target_len": 1}) for _ in range(3))
    assert len(pad_slot_rows(rows, 4)) == 4


def test_backend_pads_dp_ragged_batches(tmp_path) -> None:
    runtime = FakeMilesRuntime()
    backend = MilesCommandBackend(
        _config(actor_num_gpus_per_node=4, tensor_model_parallel_size=2),
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=runtime,
    )
    backend.accept_model("model-a", _spec())

    outputs = backend.forward_backward(
        ForwardBatch(
            items=(ForwardItem("model-a", (_datum([1, 2], 3),)),),
            loss_fn="cross_entropy",
        )
    )
    assert len(outputs) == 1
    assert len(runtime.last_slot_rows) == 2
    assert runtime.last_slot_rows[-1][1] == {
        "tokens": [1, 2],
        "target_len": 1,
        "target_tokens": [2],
        "padding": True,
        "weights": [0.0],
    }

    backend.forward_backward(
        ForwardBatch(
            items=(
                ForwardItem(
                    "model-a",
                    (
                        _datum([1, 2], 3),
                        _datum([4, 5], 6),
                    ),
                ),
            ),
            loss_fn="cross_entropy",
        )
    )
    assert len(runtime.last_slot_rows) == 2

    dp1_runtime = FakeMilesRuntime()
    dp1_backend = _backend(tmp_path / "dp1", dp1_runtime)
    dp1_backend.accept_model("model-a", _spec())
    dp1_backend.forward_backward(
        ForwardBatch(
            items=(ForwardItem("model-a", (_datum([1, 2], 3),)),),
            loss_fn="cross_entropy",
        )
    )
    assert len(dp1_runtime.last_slot_rows) == 1


def test_checkpoint_capture_persist_and_restore(tmp_path, monkeypatch) -> None:
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    monkeypatch.setenv("SPINDLE_DEFINITION_ID", "qwen3_4b_miles_lora_2k")
    backend.accept_model("model-a", _spec())
    backend.jobs["model-a"].optimizer_step = 3

    backend.capture_checkpoint(
        "model-a",
        "capture-a",
        destination="step-3",
        include_optimizer=True,
    )
    uri = backend.persist_checkpoint("capture-a", "step-3")
    assert Path(uri) == tmp_path / "checkpoints" / "step-3" / "model-a"
    metadata = json.loads((Path(uri) / "metadata.json").read_text())

    assert metadata["miles_revision"] == runtime.revision
    assert metadata["backend"] == "miles"
    assert json.loads((Path(uri) / "miles" / "metadata.json").read_text()) == {
        "sharded_backend": "torch_dist"
    }
    assert metadata["optimizer_step"] == 3
    assert (Path(uri) / "miles" / "optim_rank0.pt").exists()
    backend.load_checkpoint("model-a", uri, restore_optimizer=True)
    assert runtime.calls[-1] == (
        "load_slot",
        0,
        8,
        32.0,
        str(Path(uri) / "miles"),
        True,
    )
    assert backend.jobs["model-a"].optimizer_step == 3


@pytest.mark.parametrize("saved_layout", [None, "lora", "canonical_lora"])
@pytest.mark.parametrize("layout", ["lora", "canonical_lora"])
def test_checkpoint_layout_is_checked_before_changing_a_live_slot(
    tmp_path, saved_layout, layout
) -> None:
    backend = _backend(tmp_path)
    backend.config = backend.config.model_copy(update={"lora_type": layout})
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=True
    )
    uri = Path(backend.persist_checkpoint("capture-a", "step-1"))
    metadata_path = uri / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["lora_config"]["lora_type"] == layout
    if saved_layout is None:
        del metadata["lora_config"]["lora_type"]
    else:
        metadata["lora_config"]["lora_type"] = saved_layout
    metadata_path.write_text(json.dumps(metadata))
    backend.jobs["model-a"].optimizer_step = 7
    calls = list(backend.runtime.calls)
    if (saved_layout or "lora") == layout:
        backend.load_checkpoint("model-a", str(uri))
        assert backend.jobs["model-a"].optimizer_step == 0
    else:
        with pytest.raises(ValueError, match="LoRA layout"):
            backend.load_checkpoint("model-a", str(uri))
        assert backend.runtime.calls == calls
        assert backend.jobs["model-a"].optimizer_step == 7


def test_checkpoint_restore_refreshes_files_saved_by_another_container(
    tmp_path, monkeypatch
):
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=True
    )
    checkpoint = Path(backend.persist_checkpoint("capture-a", "step-1"))
    # Model the stale mount: the committed checkpoint is absent until reload.
    staged = tmp_path / "remote-checkpoint"
    checkpoint.rename(staged)
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "checkpoint-volume")
    refreshed = []

    def reload_volume(name):
        assert name == "checkpoint-volume"
        staged.rename(checkpoint)
        refreshed.append(name)

    monkeypatch.setattr(miles_lora, "_reload_volume", reload_volume)
    backend.load_checkpoint("model-a", str(checkpoint), restore_optimizer=True)
    assert refreshed == ["checkpoint-volume"]
    assert runtime.calls[-1] == (
        "load_slot",
        0,
        8,
        32.0,
        str(checkpoint / "miles"),
        True,
    )


def test_checkpoint_restore_rejects_different_lora_targets(
    tmp_path,
    monkeypatch,
) -> None:
    backend = _backend(tmp_path)
    monkeypatch.setenv("SPINDLE_DEFINITION_ID", "qwen3_4b_miles_lora_2k")
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a",
        "capture-a",
        destination="step-1",
        include_optimizer=False,
    )
    uri = Path(backend.persist_checkpoint("capture-a", "step-1"))
    metadata = json.loads((uri / "metadata.json").read_text())
    metadata["lora_config"]["train_attn"] = False
    (uri / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="LoRA targets"):
        backend.load_checkpoint("model-a", str(uri))


GDN_TARGETS = (
    "linear_qkv",
    "linear_proj",
    "linear_fc1",
    "linear_fc2",
    "output_layer",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


@pytest.mark.parametrize(
    "saved_modules, deployment_modules, accepted",
    [
        (None, None, True),
        (None, GDN_TARGETS, False),
        (list(GDN_TARGETS), None, False),
        (list(reversed(GDN_TARGETS)), GDN_TARGETS, True),
    ],
)
def test_checkpoint_restore_checks_target_modules(
    tmp_path, saved_modules, deployment_modules, accepted
) -> None:
    source = _backend(tmp_path / "source")
    source.accept_model("model-a", _spec())
    source.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=False
    )
    uri = Path(source.persist_checkpoint("capture-a", "step-1"))
    metadata = json.loads((uri / "metadata.json").read_text())
    if saved_modules is None:
        del metadata["lora_config"]["target_modules"]
    else:
        metadata["lora_config"]["target_modules"] = saved_modules
    overrides = (
        {} if deployment_modules is None else {"target_modules": deployment_modules}
    )
    target = _backend(tmp_path / "target", **overrides)
    target.accept_model("model-a", _spec())

    if accepted:
        target._validate_checkpoint(metadata, target.jobs["model-a"], False)
    else:
        with pytest.raises(ValueError, match="target_modules do not match"):
            target._validate_checkpoint(metadata, target.jobs["model-a"], False)


def test_checkpoint_topology_defaults_legacy_data_parallel_size(tmp_path) -> None:
    backend = _backend(tmp_path)
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=False
    )
    uri = Path(backend.persist_checkpoint("capture-a", "step-1"))
    metadata = json.loads((uri / "metadata.json").read_text())
    del metadata["topology"]["data_parallel_size"]

    backend._validate_checkpoint(metadata, backend.jobs["model-a"], False)


def test_checkpoint_topology_defaults_legacy_context_parallel_size(tmp_path) -> None:
    backend = _backend(tmp_path)
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=False
    )
    uri = Path(backend.persist_checkpoint("capture-a", "step-1"))
    metadata = json.loads((uri / "metadata.json").read_text())
    del metadata["topology"]["context_parallel_size"]

    backend._validate_checkpoint(metadata, backend.jobs["model-a"], False)


def test_checkpoint_topology_rejects_legacy_data_parallel_size_for_dp2(
    tmp_path,
) -> None:
    source = _backend(tmp_path / "source")
    source.accept_model("model-a", _spec())
    source.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=False
    )
    uri = Path(source.persist_checkpoint("capture-a", "step-1"))
    metadata = json.loads((uri / "metadata.json").read_text())

    dp2 = MilesCommandBackend(
        _config(actor_num_gpus_per_node=4, tensor_model_parallel_size=2),
        checkpoint_dir=tmp_path / "dp2" / "checkpoints",
        capture_dir=tmp_path / "dp2" / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=FakeMilesRuntime(),
    )
    dp2.accept_model("model-a", _spec())
    with pytest.raises(ValueError, match="topology"):
        dp2._validate_checkpoint(metadata, dp2.jobs["model-a"], False)


def test_sampler_capture_publishes_existing_spindle_format(
    tmp_path, monkeypatch
) -> None:
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    adapters_root = tmp_path / "stitch_adapters"
    monkeypatch.setenv("SPINDLE_STITCH_ADAPTERS_ROOT", str(adapters_root))
    monkeypatch.delenv("SPINDLE_STITCH_ADAPTERS_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_BULLETIN_VOLUME", raising=False)
    monkeypatch.delenv("SPINDLE_LORA_POOL_APP_NAME", raising=False)
    monkeypatch.delenv("SPINDLE_STITCH_CONTROL_URL", raising=False)
    backend.accept_model("model-a", _spec())

    publication = backend.capture_sampler_snapshot("model-a", "capture-a", 7)
    backend.publish_sampler_snapshot("capture-a")

    assert publication.publish_version == 7
    sw_dir = adapters_root / "model-a" / "sampler_weights"
    version_dirs = [
        p for p in sw_dir.iterdir() if p.is_dir() and p.name.startswith(".v000007-")
    ]
    assert len(version_dirs) == 1
    weights = load_file(version_dirs[0] / "adapter_model.safetensors")
    assert "base_model.model.q_proj.lora_A.weight" in weights
    assert json.loads((version_dirs[0] / "version.json").read_text()) == {
        "adapter": "model-a",
        "version": 7,
    }
    assert "capture-a" not in backend._sampler_captures


def test_sampler_snapshots_persist_concurrently_without_crossing_adapters(
    tmp_path, monkeypatch
) -> None:
    backend = _backend(tmp_path, FakeMilesRuntime())
    root = tmp_path / "stitch_adapters"
    monkeypatch.setenv("SPINDLE_STITCH_ADAPTERS_ROOT", str(root))
    monkeypatch.setenv("SPINDLE_STITCH_ADAPTERS_VOLUME", "test-volume")
    monkeypatch.delenv("SPINDLE_LORA_POOL_APP_NAME", raising=False)
    monkeypatch.delenv("SPINDLE_STITCH_CONTROL_URL", raising=False)
    commits = []
    monkeypatch.setattr(miles_lora, "_commit_volume", lambda name: commits.append(name))
    for idx, model in enumerate(["model-a", "model-b"], start=1):
        backend.accept_model(model, _spec())
        backend.capture_sampler_snapshot(model, model, 1)
        capture = backend._sampler_captures[model]
        save_file(
            {
                "base_model.model.q_proj.lora_A.weight": torch.full(
                    (2, 4), float(idx), dtype=torch.bfloat16
                )
            },
            str(capture["path"] / "adapter_model.safetensors"),
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [
            workers.submit(backend.publish_sampler_snapshot, model)
            for model in ["model-a", "model-b"]
        ]
        for future in futures:
            future.result(timeout=10)

    assert len(commits) >= 1
    for idx, model in enumerate(["model-a", "model-b"], start=1):
        sw_dir = root / model / "sampler_weights"
        version_dirs = [
            p for p in sw_dir.iterdir() if p.is_dir() and p.name.startswith(".v000001-")
        ]
        assert len(version_dirs) == 1
        loaded = load_file(version_dirs[0] / "adapter_model.safetensors")
        assert torch.equal(
            loaded["base_model.model.q_proj.lora_A.weight"],
            torch.full((2, 4), float(idx), dtype=torch.bfloat16),
        )
    assert not backend._sampler_captures


@pytest.mark.parametrize("captures_on_volume", [True, False])
def test_volume_captures_wait_for_checkpoint_persistence(
    tmp_path, monkeypatch, captures_on_volume
) -> None:
    volume = tmp_path / "volume"
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "checkpoint-volume")
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(volume))
    runtime = FakeMilesRuntime()
    runtime.checkpoint_format = "miles_adapter_state"
    backend = MilesCommandBackend(
        _config(),
        checkpoint_dir=volume / "checkpoints",
        capture_dir=(volume if captures_on_volume else tmp_path) / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=runtime,
    )
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=True
    )
    persisting, release = threading.Event(), threading.Event()

    def commit(name):
        persisting.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(miles_lora, "_commit_volume", commit)
    with ThreadPoolExecutor(max_workers=2) as workers:
        persist = workers.submit(backend.persist_checkpoint, "capture-a", "step-1")
        assert persisting.wait(timeout=5)
        export = workers.submit(backend.capture_sampler_snapshot, "model-a", "s-1", 1)
        if captures_on_volume:
            # A volume reload during the persistence copy would fail on its open files.
            with pytest.raises(TimeoutError):
                export.result(timeout=0.5)
        else:
            export.result(timeout=5)
        release.set()
        persist.result(timeout=5)
        export.result(timeout=5)


@pytest.mark.parametrize("seed", [None, 0, 7])
def test_backend_accepts_per_model_seed(tmp_path, seed) -> None:
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    spec = ModelSpec(
        base_model="Qwen/Qwen3-4B",
        parameterization="lora",
        lora_config=LoraConfig(rank=8, seed=seed),
    )
    backend.accept_model("model-a", spec)
    backend.accept_model("model-a", spec)
    assert backend.jobs["model-a"].seed == runtime.last_seed == seed
    assert len(runtime.calls) == 1
    with pytest.raises(ValueError, match="different specification"):
        backend.accept_model(
            "model-a",
            ModelSpec(
                base_model=spec.base_model,
                parameterization="lora",
                lora_config=LoraConfig(rank=8, seed=42),
            ),
        )


def test_build_executor_uses_single_process_mode(monkeypatch, tmp_path) -> None:
    config = _config()
    captured = {}

    def construct(parsed_config, **kwargs):
        captured.update(config=parsed_config, **kwargs)
        return "backend"

    monkeypatch.setenv("SPINDLE_BACKEND_CONFIG", "{}")
    monkeypatch.setenv("SPINDLE_BASE_MODEL", "Qwen/Qwen3-4B")
    monkeypatch.setattr(
        miles_lora,
        "parse_backend_config",
        lambda _value: (config, tmp_path / "checkpoints", tmp_path / "captures"),
    )
    monkeypatch.setattr(miles_lora, "MilesCommandBackend", construct)

    executor = miles_lora.build_executor()

    assert executor.backend == "backend"
    assert executor.command_group is None
    assert executor.checkpoint_persistence_group is None
    assert executor.sampler_persistence_group is None
    assert captured["config"] == config


def test_nonfinite_optimizer_skip_does_not_advance_policy(tmp_path):
    runtime = FakeMilesRuntime()
    runtime.optim_step = lambda params: {
        slot: {"skipped_nonfinite": 1.0} for slot in params
    }
    backend = _backend(tmp_path, runtime)
    backend.accept_model("model-a", _spec())
    backend.jobs["model-a"].accumulating = True
    (result,) = backend.optim_step(("model-a",), AdamParams(learning_rate=1e-5))
    assert result.metrics["update_successful:mean"] == 0.0
    assert result.metrics["skipped_nonfinite:sum"] == 1.0
    assert result.metrics["timing/optimizer_step"] == 0.0
    assert result.metrics["timing/optim_step_s"] >= 0.0
    assert result.metrics["timing/optim_step_calls"] == 1.0
    assert backend.jobs["model-a"].optimizer_step == 0
    assert not backend.jobs["model-a"].accumulating


def test_datum_preserves_explicit_targets_for_upstream():
    row = _datum_row(_datum([1, 2, 3], 4), "cross_entropy", 0)
    assert row["tokens"].tolist() == [1, 2, 3, 4]
    assert row["target_tokens"].tolist() == [2, 3, 4]


def test_weights_only_capture_excludes_optimizer(tmp_path):
    backend = _backend(tmp_path)
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "weights-only", destination="weights", include_optimizer=False
    )
    uri = Path(backend.persist_checkpoint("weights-only", "weights"))
    assert not (uri / "miles" / "optim_rank0.pt").exists()
    assert json.loads((uri / "metadata.json").read_text())["has_optimizer"] is False
    with pytest.raises(ValueError, match="optimizer"):
        backend.load_checkpoint("model-a", str(uri), restore_optimizer=True)


def test_checkpoint_restores_across_miles_revisions_with_a_warning(tmp_path, capsys):
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture-a", destination="step-1", include_optimizer=True
    )
    uri = backend.persist_checkpoint("capture-a", "step-1")
    runtime.revision = "b" * 40
    backend.load_checkpoint("model-a", uri, restore_optimizer=True)
    assert runtime.calls[-1][0] == "load_slot" and runtime.calls[-1][4]
    assert "spindle_checkpoint_revision_mismatch" in capsys.readouterr().out


def test_miles_checkpoint_storage_lifecycle_uses_control_plane_layout(tmp_path):
    backend = _backend(tmp_path, FakeMilesRuntime())
    storage = ModalCheckpointStorage(
        SimpleNamespace(reload=lambda: None, commit=lambda: None),
        str(backend.checkpoint_dir),
    )
    plane = SimpleNamespace(checkpoint_root=str(backend.checkpoint_dir))
    paths = {}
    for model in ("a", "b"):
        backend.accept_model(model, _spec())
        backend.capture_checkpoint(
            model, model, destination="final", include_optimizer=True
        )
        paths[model] = backend.persist_checkpoint(model, "final")
        path = ControlPlane.tinker_path(plane, paths[model])
        assert path == f"tinker://{model}/weights/final"
        assert ControlPlane.resolve_checkpoint_path(plane, path) == paths[model]
        backend.load_checkpoint(model, paths[model], restore_optimizer=True)

    async def check():
        assert {
            (entry["model_id"], entry["name"]) for entry in await storage.list(None)
        } == {("a", "final"), ("b", "final")}
        assert (await storage.read_metadata(paths["a"]))["backend"] == "miles"
        await storage.delete(paths["a"])
        assert await storage.list("a") == []
        assert len(await storage.list("b")) == 1

    asyncio.run(check())


@pytest.mark.parametrize("loss_fn", ["cross_entropy", "importance_sampling"])
def test_mixed_clients_only_forward_fields_consumed_by_loss(tmp_path, loss_fn):
    first = _datum([1, 2, 3], 4)
    second = _datum([1, 2, 3], 4)
    inputs = first.loss_fn_inputs
    extra = TensorData(
        data=[0.0] * len(inputs["target_tokens"].data),
        dtype="float32",
        shape=inputs["target_tokens"].shape,
    )
    inputs["advantages"] = extra
    inputs["logprobs"] = extra
    if loss_fn != "cross_entropy":
        second.loss_fn_inputs["advantages"] = extra
        second.loss_fn_inputs["logprobs"] = extra
        second.loss_fn_inputs.pop("weights")
    batch = ForwardBatch(
        items=(ForwardItem("a", (first,)), ForwardItem("b", (second,))),
        loss_fn=loss_fn,
        loss_fn_config={},
    )
    rows = [row for _, row in prepare_batch(batch, {"a": 0, "b": 1}).slot_rows]
    assert rows[0].keys() == rows[1].keys()
    assert ("weights" in rows[0]) == (loss_fn == "cross_entropy")
    assert ("sampling_logprobs" in rows[0]) == (loss_fn != "cross_entropy")


def test_sequence_alignment_pads_rows_and_trims_returned_logprobs(tmp_path) -> None:
    runtime = FakeMilesRuntime()
    backend = MilesCommandBackend(
        _config(
            actor_num_gpus_per_node=8,
            tensor_model_parallel_size=8,
            context_parallel_size=3,
            actor_num_nodes=3,
            align_sequences_to_parallel_layout=True,
        ),
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=runtime,
    )
    backend.accept_model("a", _spec())
    datum = _datum(list(range(1, 11)), 11)
    outputs = backend.forward_backward(
        ForwardBatch(
            items=(ForwardItem("a", (datum,)),),
            loss_fn="cross_entropy",
            loss_fn_config={},
        )
    )

    (_, row), *_ = runtime.last_slot_rows
    assert len(row["tokens"]) == 48
    assert row["target_len"] == 47
    assert row["weights"][10:] == [0.0] * 37
    assert len(outputs[0].loss_fn_outputs[0]["logprobs"].data) == 10


def test_sequence_alignment_is_off_by_default() -> None:
    assert _config().sequence_alignment == 1
    batch = ForwardBatch(
        items=(ForwardItem("a", (_datum([1, 2, 3], 4),)),),
        loss_fn="cross_entropy",
        loss_fn_config={},
    )
    (_, row), *_ = prepare_batch(batch, {"a": 0}).slot_rows
    assert row["target_len"] == 3


@pytest.mark.parametrize(
    "name", ["learning_rate", "beta1", "beta2", "eps", "weight_decay", "grad_clip_norm"]
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_adam_parameters_rejected_before_runtime(name, value):
    values = {
        "learning_rate": 1e-4,
        "beta1": 0.9,
        "beta2": 0.99,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
    }
    values[name] = value
    with pytest.raises(ValueError, match="finite"):
        _adam_parameters(SimpleNamespace(**values))


@pytest.mark.parametrize("outcome", [{"error": "worker update failed"}, {}])
def test_optimizer_worker_failure_is_fatal(tmp_path, outcome):
    runtime = FakeMilesRuntime()
    backend = _backend(tmp_path, runtime)
    backend.accept_model("a", _spec())
    backend.jobs["a"].accumulating = True
    runtime.optim_step = lambda parameters: {0: outcome}
    with pytest.raises(BackendFailed):
        backend.optim_step(("a",), AdamParams(learning_rate=1e-4))


class _FakeCheckpointVolume:
    """A volume whose committed state holds shards this container never wrote."""

    def __init__(self, entries: list[str], copies: list) -> None:
        self.entries = entries
        self.copies = copies

    def commit(self) -> None:
        pass

    def reload(self) -> None:
        raise AssertionError("a colocated engine keeps a capture file open")

    def listdir(self, path):
        return [SimpleNamespace(path=f"{path}/{name}") for name in self.entries]

    def copy_files(self, src_paths, dst_path, recursive=False) -> None:
        self.copies.append((tuple(src_paths), dst_path, recursive))


def _install_environment(monkeypatch, tmp_path, entries, copies) -> None:
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        modal.Volume,
        "from_name",
        staticmethod(lambda *args, **kwargs: _FakeCheckpointVolume(entries, copies)),
    )


def test_installing_a_capture_copies_the_shards_of_every_node(monkeypatch, tmp_path):
    entries = ["__0_0.distcp", "__1_0.distcp", "metadata.json"]
    copies: list = []
    _install_environment(monkeypatch, tmp_path, entries, copies)
    source = tmp_path / ".captures" / "engine" / "capture-a"
    source.mkdir(parents=True)
    (source / "__0_0.distcp").write_text("mine")

    _install_capture(
        source, tmp_path / "000000" / "model-a", overwrite=False, world_size=2
    )

    assert copies == [
        (
            (
                ".captures/engine/capture-a/__0_0.distcp",
                ".captures/engine/capture-a/__1_0.distcp",
                ".captures/engine/capture-a/metadata.json",
            ),
            "000000/model-a",
            True,
        )
    ]


def test_a_capture_short_of_a_nodes_shards_is_refused(monkeypatch, tmp_path):
    copies: list = []
    _install_environment(monkeypatch, tmp_path, ["__0_0.distcp"], copies)
    source = tmp_path / ".captures" / "engine" / "capture-a"
    source.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="1 of 2 shards"):
        _install_capture(
            source, tmp_path / "000000" / "model-a", overwrite=False, world_size=2
        )
    assert copies == []


@pytest.mark.parametrize(
    "targets,expected",
    [
        (
            (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "lm_head",
            ),
            (True, True, True),
        ),
        (("model.layers.0.self_attn.q_proj",), (True, False, False)),
        (("gate_proj", "up_proj", "down_proj"), (False, True, False)),
        (("lm_head",), (False, False, True)),
    ],
)
def test_hf_targets_match_tinker_training_flags(targets, expected):
    assert lora_target_flags(targets) == expected


@pytest.mark.parametrize("changed", ["checkpoint_format", "target_modules"])
def test_native_checkpoint_rejects_incompatible_adapter_before_slot_load(
    tmp_path, changed
):
    runtime = FakeMilesRuntime()
    runtime.checkpoint_format = "miles_adapter_state"
    backend = _backend(tmp_path, runtime)
    backend.accept_model("model-a", _spec())
    backend.capture_checkpoint(
        "model-a", "capture", destination="step", include_optimizer=True
    )
    checkpoint = Path(backend.persist_checkpoint("capture", "step"))
    metadata_path = checkpoint / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if changed == "checkpoint_format":
        metadata[changed] = "miles_torch_dist"
    else:
        metadata["lora_config"][changed] = ["different_target"]
    metadata_path.write_text(json.dumps(metadata))
    previous = list(runtime.calls)
    with pytest.raises(ValueError):
        backend.load_checkpoint("model-a", str(checkpoint), restore_optimizer=True)
    assert runtime.calls == previous


def test_seed_on_older_image_is_rejected_without_touching_live_slots(tmp_path):
    runtime = FakeMilesRuntime()
    runtime.supports_seed = False
    backend = _backend(tmp_path, runtime)
    backend.accept_model("existing", _spec())
    previous = list(runtime.calls)
    with pytest.raises(ValueError, match=r"Miles load_slot\(seed="):
        backend.accept_model(
            "seeded",
            ModelSpec(
                base_model="Qwen/Qwen3-4B",
                parameterization="lora",
                lora_config=LoraConfig(rank=8, seed=0),
            ),
        )
    assert runtime.calls == previous
    assert set(backend.jobs) == {"existing"}


class AsyncFakeMilesRuntime(FakeMilesRuntime):
    supports_async_checkpoint = True
    checkpoint_format = "miles_adapter_state"

    def __init__(self, *, corrupt_persist: bool = False) -> None:
        super().__init__()
        self.corrupt_persist = corrupt_persist
        self.captured: dict[str, dict] = {}
        self.dropped: list[str] = []
        self.sampler_captures: dict[str, dict] = {}
        self.volume_events: list[str] | None = None
        self.persist_gate: threading.Event | None = None
        self.persist_entered: threading.Event | None = None

    def capture_slot_checkpoint(self, slot, snapshot_id, *, include_optimizer=True):
        self.calls.append(
            ("capture_slot_checkpoint", slot, snapshot_id, include_optimizer)
        )
        self.captured[snapshot_id] = {
            "slot": slot,
            "include_optimizer": include_optimizer,
        }
        return {"snapshot_id": snapshot_id, "bytes": 16}

    def persist_slot_checkpoint(
        self, snapshot_id, directory, *, cross_node=False, timeout=None
    ):
        self.calls.append(
            ("persist_slot_checkpoint", snapshot_id, directory, cross_node)
        )
        if self.persist_entered is not None:
            self.persist_entered.set()
        if self.persist_gate is not None:
            self.persist_gate.wait(timeout=5.0)
        self.captured.pop(snapshot_id, None)
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_parametrization.json").write_text(
            json.dumps({"format_version": 1})
        )
        dcp.save(
            {
                "adapter.weight": torch.tensor([1.0, 2.0]),
                "optimizer.step": torch.tensor(1),
            },
            checkpoint_id=path / "adapter_state",
            no_dist=True,
        )
        if self.corrupt_persist:
            next((path / "adapter_state").glob("*.distcp")).unlink()
        if cross_node and self.volume_events is not None:
            self.volume_events.append("worker_commit")
        return str(path)

    def drop_slot_checkpoint(self, snapshot_id):
        self.calls.append(("drop_slot_checkpoint", snapshot_id))
        self.dropped.append(snapshot_id)
        self.captured.pop(snapshot_id, None)

    def capture_sampler_snapshot(self, *, slot, capture_id, rank, alpha):
        self.calls.append(("capture_sampler_snapshot", slot, capture_id, rank, alpha))
        self.sampler_captures[capture_id] = {"slot": slot}

    def publish_sampler_snapshot(
        self,
        *,
        capture_id,
        model_id,
        publish_version,
        bulletin_root,
        bulletin_volume=None,
        timeout=None,
    ):
        self.calls.append(
            (
                "publish_sampler_snapshot",
                capture_id,
                model_id,
                publish_version,
                bulletin_root,
            )
        )
        self.sampler_captures.pop(capture_id, None)


def _async_backend(
    tmp_path: Path, runtime: AsyncFakeMilesRuntime, *, nodes: int = 1
) -> MilesCommandBackend:
    config = MilesBackendConfig(
        hf_checkpoint="/assets/base",
        model_type="qwen3-4B",
        actor_num_nodes=nodes,
        actor_num_gpus_per_node=1,
        max_lora_slots=4,
    )
    return MilesCommandBackend(
        config,
        checkpoint_dir=tmp_path / "checkpoints",
        capture_dir=tmp_path / "captures",
        base_model="Qwen/Qwen3-4B",
        runtime=runtime,
    )


def test_async_checkpoint_startup_preserves_other_trainers_and_recovers_backup(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(miles_lora, "_reload_volume", lambda name: None)
    monkeypatch.setattr(miles_lora, "_commit_volume", lambda name: None)

    ckpt_dir = tmp_path / "checkpoints"
    setup_backend = _async_backend(tmp_path, AsyncFakeMilesRuntime())
    setup_backend.accept_model("tenant-a", _spec())
    setup_backend.jobs["tenant-a"].optimizer_step = 7
    setup_backend.capture_checkpoint(
        "tenant-a", "snap-0", destination="latest", include_optimizer=True
    )
    target = Path(setup_backend.persist_checkpoint("snap-0", "latest", overwrite=False))
    (target / "marker.txt").write_text("surviving-backup")

    # Simulate an overwrite crash after moving target -> retiring backup, plus another live trainer's staging dir.
    retiring_only = target.parent / ".spindle-retiring.tenant-a.snap1"
    os.rename(target, retiring_only)
    live_staging = ckpt_dir / "step-1" / ".spindle-staging.other-model.snap2"
    live_staging.mkdir(parents=True)
    dot_baseline = ckpt_dir / ".baseline" / "tenant-a"
    dot_baseline.mkdir(parents=True)
    (dot_baseline / "metadata.json").write_text("{}")

    # Fresh trainer startup must NOT delete another live trainer's staging dir or an unrecovered backup.
    backend = _async_backend(tmp_path, AsyncFakeMilesRuntime())
    assert live_staging.is_dir()
    assert retiring_only.is_dir()
    assert (dot_baseline / "metadata.json").is_file()

    # Loading the checkpoint recovers the surviving backup automatically.
    backend.accept_model("tenant-a", _spec())
    assert not target.exists()
    backend.load_checkpoint("tenant-a", str(target), restore_optimizer=True)
    assert target.is_dir() and (target / "marker.txt").read_text() == "surviving-backup"
    assert not retiring_only.exists()
    assert backend.jobs["tenant-a"].optimizer_step == 7


def test_async_checkpoint_one_node_single_commit_zero_copytree_and_drop_on_exists(
    tmp_path: Path, monkeypatch
) -> None:
    events: list[str] = []
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setattr(
        miles_lora, "_commit_volume", lambda name: events.append("commit")
    )
    monkeypatch.setattr(
        miles_lora, "_reload_volume", lambda name: events.append("reload")
    )

    def forbid_copytree(*args, **kwargs):
        raise AssertionError("async checkpoint persist must not call shutil.copytree")

    monkeypatch.setattr(shutil, "copytree", forbid_copytree)

    runtime = AsyncFakeMilesRuntime()
    backend = _async_backend(tmp_path, runtime, nodes=1)
    backend.accept_model("tenant-a", _spec())
    backend.capture_checkpoint(
        "tenant-a", "snap-1", destination="step-1", include_optimizer=True
    )

    target = Path(backend.persist_checkpoint("snap-1", "step-1", overwrite=False))
    assert (target / "metadata.json").is_file()
    assert (target / "miles" / "adapter_parametrization.json").is_file()
    assert events == ["reload", "commit"]
    assert runtime.dropped == []

    # Second save with overwrite=False fails before persist_slot_checkpoint and drops the snapshot.
    backend.capture_checkpoint(
        "tenant-a", "snap-2", destination="step-1", include_optimizer=True
    )
    with pytest.raises(FileExistsError):
        backend.persist_checkpoint("snap-2", "step-1", overwrite=False)
    assert runtime.dropped == ["snap-2"]
    assert not any(
        c[0] == "persist_slot_checkpoint" and c[1] == "snap-2" for c in runtime.calls
    )


def test_async_checkpoint_two_node_commits_and_cleans_up_staging_on_failure(
    tmp_path: Path, monkeypatch
) -> None:
    events: list[str] = []
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setattr(
        miles_lora, "_commit_volume", lambda name: events.append("head_commit")
    )
    monkeypatch.setattr(
        miles_lora, "_reload_volume", lambda name: events.append("head_reload")
    )

    def forbid_copytree(*args, **kwargs):
        raise AssertionError("2-node async persist must not call shutil.copytree")

    monkeypatch.setattr(shutil, "copytree", forbid_copytree)

    runtime = AsyncFakeMilesRuntime()
    runtime.volume_events = events
    backend = _async_backend(tmp_path, runtime, nodes=2)
    backend.accept_model("tenant-a", _spec())
    backend.capture_checkpoint(
        "tenant-a", "snap-1", destination="step-1", include_optimizer=True
    )
    target = Path(backend.persist_checkpoint("snap-1", "step-1", overwrite=False))
    assert (target / "metadata.json").is_file()
    assert events == ["head_reload", "worker_commit", "head_reload", "head_commit"]

    # On 2-node validation failure after worker commit, staging is removed and committed.
    events.clear()
    runtime.corrupt_persist = True
    backend.capture_checkpoint(
        "tenant-a", "snap-bad", destination="step-2", include_optimizer=True
    )
    with pytest.raises(ValueError, match="missing or truncated"):
        backend.persist_checkpoint("snap-bad", "step-2", overwrite=False)
    assert events == ["head_reload", "worker_commit", "head_reload", "head_commit"]
    assert not list((tmp_path / "checkpoints" / "step-2").glob(".spindle-staging.*"))
    assert runtime.dropped == []


def test_async_checkpoint_overwrite_commit_ordering_and_rollback_safety(
    tmp_path: Path, monkeypatch
) -> None:
    events: list[str] = []
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setattr(miles_lora, "_reload_volume", lambda name: None)

    runtime = AsyncFakeMilesRuntime()
    backend = _async_backend(tmp_path, runtime, nodes=1)
    backend.accept_model("tenant-a", _spec())

    # Initial save.
    monkeypatch.setattr(
        miles_lora, "_commit_volume", lambda name: events.append("commit")
    )
    backend.capture_checkpoint(
        "tenant-a", "snap-v1", destination="latest", include_optimizer=True
    )
    target = Path(backend.persist_checkpoint("snap-v1", "latest", overwrite=False))
    (target / "marker.txt").write_text("v1")
    events.clear()

    # Successful overwrite: commit must happen strictly BEFORE backup deletion.
    real_rmtree = shutil.rmtree

    def tracked_rmtree(path, *args, **kwargs):
        if Path(path).name.startswith(".spindle-retiring."):
            events.append("delete_backup")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", tracked_rmtree)
    backend.capture_checkpoint(
        "tenant-a", "snap-v2", destination="latest", include_optimizer=True
    )
    backend.persist_checkpoint("snap-v2", "latest", overwrite=True)
    assert events.index("commit") < events.index("delete_backup")
    assert not (target / "marker.txt").exists()
    assert not list(target.parent.glob(".spindle-retiring.*"))

    # Failed commit after rename preserves backup.
    (target / "marker.txt").write_text("v2")
    monkeypatch.setattr(
        miles_lora,
        "_commit_volume",
        lambda name: (_ for _ in ()).throw(OSError("commit failed")),
    )
    backend.capture_checkpoint(
        "tenant-a", "snap-v3", destination="latest", include_optimizer=True
    )
    with pytest.raises(OSError, match="commit failed"):
        backend.persist_checkpoint("snap-v3", "latest", overwrite=True)
    backups = list(target.parent.glob(".spindle-retiring.*"))
    assert len(backups) == 1 and (backups[0] / "marker.txt").read_text() == "v2"
    real_rmtree(backups[0])

    # Failed rename with rollback failure preserves backup and cleans up staging.
    monkeypatch.setattr(miles_lora, "_commit_volume", lambda name: None)
    (target / "marker.txt").write_text("v3-live")
    real_rename = os.rename

    def failing_rename(src, dst):
        src_p = Path(src)
        if src_p.name.startswith(".spindle-staging."):
            raise OSError("install rename failed")
        if src_p.name.startswith(".spindle-retiring."):
            raise OSError("rollback rename failed")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", failing_rename)
    backend.capture_checkpoint(
        "tenant-a", "snap-v4", destination="latest", include_optimizer=True
    )
    with pytest.raises(OSError, match="install rename failed"):
        backend.persist_checkpoint("snap-v4", "latest", overwrite=True)
    backups = list(target.parent.glob(".spindle-retiring.*"))
    assert len(backups) == 1 and (backups[0] / "marker.txt").read_text() == "v3-live"
    assert not list(target.parent.glob(".spindle-staging.*"))


def test_remote_sampler_publish_never_touches_checkpoints_or_lock(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("SPINDLE_BULLETIN_ROOT", str(tmp_path / "bulletin"))
    runtime = AsyncFakeMilesRuntime()
    runtime.persist_entered = threading.Event()
    runtime.persist_gate = threading.Event()
    backend = _async_backend(tmp_path, runtime, nodes=1)
    backend.accept_model("tenant-a", _spec())
    backend.accept_model("tenant-b", _spec())

    backend.capture_checkpoint(
        "tenant-a", "snap-a", destination="ckpt", include_optimizer=True
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        persisting = pool.submit(backend.persist_checkpoint, "snap-a", "ckpt")
        assert runtime.persist_entered.wait(timeout=5.0)

        # While checkpoint_io_lock is held by persist_checkpoint, tenant-b captures & publishes sampler without blocking.
        pub = backend.capture_sampler_snapshot("tenant-b", "cap-b", 1)
        assert pub.publish_version == 1
        backend.publish_sampler_snapshot("cap-b")
        assert not (tmp_path / "captures" / "sampler").exists()

        runtime.persist_gate.set()
        persisting.result(timeout=5.0)


def test_checkpoint_persistence_concurrency_config_defaults_and_validation() -> None:
    assert BaseConfig.checkpoint_persistence_concurrency == 1
    cfg_a = DeploymentConfig.create(
        BaseConfig(
            name="test-a",
            model="Qwen/Qwen3-4B",
            miles_cfg={"model_type": "qwen3-4B"},
        )
    )
    cfg_b = DeploymentConfig.create(
        BaseConfig(
            name="test-a",
            model="Qwen/Qwen3-4B",
            checkpoint_persistence_concurrency=2,
            miles_cfg={"model_type": "qwen3-4B"},
        )
    )
    assert cfg_a.trainer_identity() != cfg_b.trainer_identity()

    megatron_recipe = BaseConfig(
        name="fft-a",
        model="Qwen/Qwen3-4B",
        backend="megatron",
        parameterization="full",
        checkpoint_persistence_concurrency=2,
        sampler_persistence_concurrency=1,
    )
    with pytest.raises(
        ValueError, match="Megatron requires checkpoint_persistence_concurrency: 1"
    ):
        backend_config(megatron_recipe)
