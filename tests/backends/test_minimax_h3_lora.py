from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from diffusers import MiniMaxH3Transformer3DModel  # noqa: E402
from tinker import AdamParams, Datum, LoraConfig, ModelInput, TensorData  # noqa: E402

from tinker.proto.request_conv import forward_backward_request_to_proto  # noqa: E402
from tinker.types import ForwardBackwardInput, ForwardBackwardRequest  # noqa: E402

from spindle.backends import minimax_h3_lora  # noqa: E402
from spindle.backends.contract import ForwardBatch, ForwardItem, ModelSpec  # noqa: E402
from spindle.engine.ingress import decode_forward_backward  # noqa: E402
from spindle.engine.training_transport import decode_payload, encode_payload  # noqa: E402
from spindle.providers.modal.checkpoint_storage import _scan_checkpoints  # noqa: E402

BASE_MODEL = "MiniMaxAI/MiniMax-H3"
TEXT_ROWS, VIDEO_ROWS, AUDIO_ROWS = 3, 8, 2


def tiny_transformer() -> MiniMaxH3Transformer3DModel:
    torch.manual_seed(0)
    return MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        audio_in_channels=4,
        text_dim=8,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    )


def flow_matching_datum(seed: int = 0) -> Datum:
    rng = np.random.default_rng(seed)
    rows = TEXT_ROWS + VIDEO_ROWS + AUDIO_ROWS
    tags = [1] * TEXT_ROWS + [0] * VIDEO_ROWS + [2] * AUDIO_ROWS

    def floats(*shape: int) -> TensorData:
        return TensorData(
            data=rng.standard_normal(shape).astype(np.float32), dtype="float32"
        )

    def ints(values: list[int] | np.ndarray) -> TensorData:
        return TensorData(data=np.asarray(values, dtype=np.int64), dtype="int64")

    return Datum(
        model_input=ModelInput(chunks=[]),
        loss_fn_inputs={
            "hidden_states": floats(VIDEO_ROWS, 16),
            "audio_hidden_states": floats(AUDIO_ROWS, 4),
            "encoder_hidden_states": floats(TEXT_ROWS, 8),
            "timestep": TensorData(
                data=np.array([0.7], dtype=np.float32), dtype="float32"
            ),
            "timestep_indices": ints([0] * rows),
            "token_tags": ints(tags),
            "position_ids": ints(np.zeros((rows, 3), dtype=np.int64)),
            "text_indices": ints(list(range(TEXT_ROWS))),
            "video_indices": ints(list(range(TEXT_ROWS, TEXT_ROWS + VIDEO_ROWS))),
            "audio_indices": ints(list(range(TEXT_ROWS + VIDEO_ROWS, rows))),
            "video_target": floats(VIDEO_ROWS, 16),
            "audio_target": floats(AUDIO_ROWS, 4),
        },
    )


@pytest.fixture
def backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> minimax_h3_lora.MiniMaxH3LoraBackend:
    class Volume:
        def commit(self) -> None: ...

        def reload(self) -> None: ...

    monkeypatch.setattr(
        minimax_h3_lora.modal.Volume, "from_name", lambda *args, **kwargs: Volume()
    )
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "checkpoints")
    config = minimax_h3_lora.H3BackendConfig(
        checkpoint_dir=tmp_path,
        hf_checkpoint=tmp_path,
        max_lora_slots=2,
        gradient_checkpointing=False,
    )
    return minimax_h3_lora.MiniMaxH3LoraBackend(
        config, tiny_transformer(), base_model=BASE_MODEL
    )


def accept(backend: minimax_h3_lora.MiniMaxH3LoraBackend, model_id: str) -> None:
    spec = ModelSpec(BASE_MODEL, "lora", LoraConfig(rank=4, seed=1))
    backend.accept_model(model_id, spec)


def train_step(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend, model_id: str, datum: Datum
) -> float:
    (output,) = backend.forward_backward(
        ForwardBatch((ForwardItem(model_id, (datum,)),), "flow_matching")
    )
    backend.optim_step((model_id,), AdamParams(learning_rate=1e-2))
    return output.metrics["loss:sum"]


def adapter_weights(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend, model_id: str
) -> dict[str, torch.Tensor]:
    return backend._adapter_state(backend.adapters[model_id].slot)


def test_training_one_tenant_leaves_the_other_adapter_untouched(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend,
) -> None:
    accept(backend, "trained")
    accept(backend, "idle")
    idle_before = adapter_weights(backend, "idle")
    datum = flow_matching_datum()

    losses = [train_step(backend, "trained", datum) for _ in range(8)]

    assert losses[-1] < losses[0]
    for name, value in adapter_weights(backend, "idle").items():
        torch.testing.assert_close(value, idle_before[name])


def test_checkpoint_round_trip_restores_adapter_and_optimizer(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend,
) -> None:
    accept(backend, "run")
    datum = flow_matching_datum()
    train_step(backend, "run", datum)
    saved = adapter_weights(backend, "run")
    backend.capture_checkpoint(
        "run", "snap", destination="step1", include_optimizer=True
    )
    uri = backend.persist_checkpoint("snap", "step1")
    train_step(backend, "run", datum)

    backend.load_checkpoint("run", uri, restore_optimizer=True)

    assert backend.adapters["run"].optimizer_step == 1
    for name, value in adapter_weights(backend, "run").items():
        torch.testing.assert_close(value, saved[name])
    [listed] = _scan_checkpoints(str(backend.config.checkpoint_dir), "run")
    assert listed["path"] == uri
    assert listed["metadata"]["parameterization"] == {"type": "lora"}
    assert listed["metadata"]["lora_config"]["rank"] == 4


@pytest.mark.parametrize(
    "lora, restore_optimizer, match",
    [
        (LoraConfig(rank=8, seed=1), False, "LoRA settings"),
        (LoraConfig(rank=4, seed=1, train_mlp=False), False, "LoRA settings"),
        (LoraConfig(rank=4, seed=1), True, "without optimizer state"),
    ],
)
def test_loading_a_checkpoint_into_a_different_adapter_is_rejected(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend,
    lora: LoraConfig,
    restore_optimizer: bool,
    match: str,
) -> None:
    accept(backend, "saved")
    backend.capture_checkpoint(
        "saved", "snap", destination="step0", include_optimizer=False
    )
    uri = backend.persist_checkpoint("snap", "step0")
    backend.accept_model("other", ModelSpec(BASE_MODEL, "lora", lora))

    with pytest.raises(ValueError, match=match):
        backend.load_checkpoint("other", uri, restore_optimizer=restore_optimizer)


def test_rejected_adapters_do_not_use_up_slots(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend,
) -> None:
    neither = LoraConfig(rank=4, train_attn=False, train_mlp=False, train_unembed=False)
    for index in range(backend.config.max_lora_slots + 1):
        with pytest.raises(ValueError, match="train_attn or train_mlp"):
            backend.accept_model(f"bad{index}", ModelSpec(BASE_MODEL, "lora", neither))
    accept(backend, "good")


def test_datum_without_flow_matching_inputs_names_the_missing_fields(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend,
) -> None:
    accept(backend, "run")
    datum = Datum(model_input=ModelInput.from_ints([1, 2, 3]), loss_fn_inputs={})

    with pytest.raises(ValueError, match=r"missing.*hidden_states"):
        backend.forward_backward(
            ForwardBatch((ForwardItem("run", (datum,)),), "flow_matching")
        )


def test_datum_sent_through_the_sdk_and_engine_trains_like_the_original(
    backend: minimax_h3_lora.MiniMaxH3LoraBackend,
) -> None:
    accept(backend, "run")
    datum = flow_matching_datum()
    request = ForwardBackwardRequest(
        forward_backward_input=ForwardBackwardInput(
            data=[datum], loss_fn="flow_matching"
        ),
        model_id="run",
        seq_id=1,
    )
    body = forward_backward_request_to_proto(request).SerializeToString()
    _, _, _, payload = decode_forward_backward(body, "application/x-protobuf")
    (received,) = decode_payload(encode_payload(payload)).data

    batches = [
        ForwardBatch((ForwardItem("run", (item,)),), "flow_matching", forward_only=True)
        for item in (datum, received)
    ]
    direct, transported = (
        backend.forward_backward(batch)[0].metrics["loss:sum"] for batch in batches
    )

    assert transported == pytest.approx(direct)
