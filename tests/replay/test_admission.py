from types import SimpleNamespace

import pytest
from tinker import types

from spindle.backends import ForwardBatch, ForwardItem
from spindle.backends.miles_config import MilesBackendConfig
from spindle.backends.megatron_runtime.common.forward_backward import (
    build_sequence_batches,
)
from spindle.backends.miles_runtime.data import prepare_batch
from spindle.engine import OperationKind
from spindle.engine.server import Engine
from tests.backends.test_miles import _backend, _spec


def replay_datum():
    return types.Datum(
        model_input=types.ModelInput.from_ints([1, 2, 3, 5]),
        loss_fn_inputs={
            "target_tokens": [2, 3, 5, 6],
            "advantages": [0.0, 0.0, 1.0, 1.0],
            "logprobs": [0.0, 0.0, -0.2, -0.3],
            "routed_experts": types.TensorData(
                data=list(range(8)), dtype="int64", shape=[4, 2, 1]
            ),
            "sampling_mask_ids": types.TensorData(
                data=[5, 7, 6, 8, 9], dtype="int64", shape=[5]
            ),
            "sampling_mask_offsets": types.TensorData(
                data=[0, 0, 0, 2, 5], dtype="int64", shape=[5]
            ),
        },
    )


def test_context_parallel_alignment_preserves_routes_and_supports():
    prepared = prepare_batch(
        ForwardBatch(items=(ForwardItem("m", (replay_datum(),)),), loss_fn="ppo"),
        {"m": 0},
        sequence_alignment=8,
    )
    row = prepared.slot_rows[0][1]
    assert prepared.target_lengths == (4,)
    assert row["tokens"].tolist() == [1, 2, 3, 5, 6, 6, 6, 6]
    assert row["target_len"] == 7
    assert row["routed_experts"]["shape"] == [7, 2, 1]
    assert row["routed_experts"]["values"].tolist() == [*range(8), *([-1] * 6)]
    assert row["sampling_mask_offsets"].tolist() == [0, 0, 0, 2, 5, 5, 5, 5]
    assert row["sampling_mask_ids"].tolist() == [5, 7, 6, 8, 9]
    assert row["advantages"].tolist() == [0, 0, 1, 1, 0, 0, 0]


def test_router_requests_not_coalesced_with_ordinary_requests():
    datum = replay_datum()
    plain = types.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={
            k: v for k, v in datum.loss_fn_inputs.items() if k != "routed_experts"
        },
    )

    def key(d):
        return Engine._forward_backward_batch_key(
            SimpleNamespace(
                kind=OperationKind.FORWARD_BACKWARD,
                payload=types.ForwardBackwardInput(data=[d], loss_fn="ppo"),
            )
        )

    assert key(datum) != key(plain)
    assert key(datum) == key(replay_datum())


@pytest.mark.parametrize("explicit_disable", [False, True])
def test_router_requires_enabled_trainer(tmp_path, explicit_disable):
    backend = _backend(tmp_path)
    if explicit_disable:
        backend.config = MilesBackendConfig.model_validate(
            {
                **backend.config.model_dump(),
                "cli_options": {"use_rollout_routing_replay": False},
                "extra_args": ("--use-rollout-routing-replay",),
            }
        )
    backend.accept_model("m", _spec())
    with pytest.raises(ValueError, match="use-rollout-routing-replay"):
        backend.forward_backward(
            ForwardBatch(
                items=(ForwardItem("m", (replay_datum(),)),),
                loss_fn="ppo",
                loss_fn_config={"sampling_temperature": 0.7},
            )
        )
    assert not any(c[0] == "forward_backward" for c in backend.runtime.calls)


@pytest.mark.parametrize("setting", ["cli_options", "extra_args"])
def test_router_accepts_enabled_native_option(tmp_path, setting):
    backend = _backend(tmp_path)
    options = (
        {"cli_options": {"use_rollout_routing_replay": True}}
        if setting == "cli_options"
        else {"extra_args": ("--use-rollout-routing-replay",)}
    )
    backend.config = MilesBackendConfig.model_validate(
        {**backend.config.model_dump(), **options}
    )
    backend.accept_model("m", _spec())
    backend.forward_backward(
        ForwardBatch(
            items=(ForwardItem("m", (replay_datum(),)),),
            loss_fn="ppo",
            loss_fn_config={"sampling_temperature": 0.7},
        )
    )
    assert any(c[0] == "forward_backward" for c in backend.runtime.calls)


@pytest.mark.parametrize("temperature", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_mask_requires_explicit_positive_temperature(tmp_path, temperature):
    backend = _backend(tmp_path)
    backend.accept_model("m", _spec())
    datum = replay_datum()
    datum = types.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={
            k: v for k, v in datum.loss_fn_inputs.items() if k != "routed_experts"
        },
    )
    config = {} if temperature is None else {"sampling_temperature": temperature}
    with pytest.raises(ValueError, match="sampling_temperature"):
        backend.forward_backward(
            ForwardBatch(
                items=(ForwardItem("m", (datum,)),),
                loss_fn="ppo",
                loss_fn_config=config,
            )
        )
    assert not any(c[0] == "forward_backward" for c in backend.runtime.calls)


def test_unsupported_backend_rejects_replay():
    with pytest.raises(ValueError, match="Miles LoRA backend"):
        build_sequence_batches(
            ForwardBatch(items=(ForwardItem("m", (replay_datum(),)),), loss_fn="ppo"),
            None,
            max_slots=None,
            max_seq_length=32,
        )
