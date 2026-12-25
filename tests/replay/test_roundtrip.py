import asyncio
import base64
import json
import math
from pathlib import Path
import struct

import httpx
import pytest
import tinker
from tinker import types
from tinker.proto.request_conv import forward_backward_request_to_proto

from spindle.backends.miles_runtime.data import _datum_row, pad_slot_rows
from spindle.backends.miles_runtime.replay_data import add_replay_to_train_data
from spindle.engine.ingress import decode_forward_backward
from spindle.engine.operations import serialize_operation_payload
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.lora_sidecar import create_app as create_sidecar_app
from spindle.inference.sampling import sample_task
from spindle.stability import (
    CapturePlan,
    InMemoryCaptureStore,
    extract_captured_sequence,
    fetch_and_assemble_payload,
)


def captured():
    routes = list(range(8))  # four input positions, two layers, top-1
    return {
        "finish_reason": "length",
        "output_token_logprobs": [[-2.0, 5], [-3.0, 6]],
        "output_token_sampling_logprobs": [-0.2, -0.3],
        "output_token_sampling_mask": [[5, 7], [6, 8, 9]],
        "routed_experts": base64.b64encode(struct.pack("<8i", *routes)).decode(),
    }


def _provenance_datum(seq_id: str) -> types.Datum:
    return types.Datum(
        model_input=types.ModelInput.from_ints([1, 2, 3, 5]),
        loss_fn_inputs={
            "target_tokens": [2, 3, 5, 6],
            "advantages": [0.0, 0.0, 1.0, 1.0],
        },
    ).with_provenance(
        model_input=[
            tinker.PromptProvenanceSpan(sequence_id=seq_id, offset=0, length=3),
            tinker.SampledProvenanceSpan(sequence_id=seq_id, offset=0, length=1),
        ],
        loss_fn_inputs=[
            tinker.PromptProvenanceSpan(sequence_id=seq_id, offset=1, length=2),
            tinker.SampledProvenanceSpan(sequence_id=seq_id, offset=0, length=2),
        ],
    )


@pytest.mark.parametrize("encoding", ["json", "protobuf"])
def test_sampler_sidecar_to_miles_training_roundtrip(tmp_path, encoding):
    sent = []
    store = InMemoryCaptureStore()

    def sglang(req):
        sent.append(json.loads(req.content))
        return httpx.Response(200, json={"meta_info": captured()})

    sidecar = create_sidecar_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(sglang),
    )

    async def sample_and_assemble():
        async with (
            sidecar.router.lifespan_context(sidecar),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=sidecar), base_url="http://sidecar"
            ) as client,
        ):
            result = await sample_task(
                {
                    "request_id": "r",
                    "session_id": "sess-1",
                    "capture_plan": {
                        "routed_experts": True,
                        "sampling_mask": True,
                        "sampling_probabilities": False,
                    },
                    "payload": {
                        "prompt": {
                            "chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]
                        },
                        "sampling_params": {
                            "max_tokens": 2,
                            "temperature": 0.7,
                            "top_p": 0.9,
                        },
                        "num_samples": 2,
                    },
                },
                "http://sidecar",
                client=client,
                capture_store=store,
                capture_num_layers=2,
                capture_experts_per_token=1,
            )
        assert len(sent) == 2
        assert all(
            r["return_routed_experts"]
            and r["return_sampling_mask"]
            and r["routed_experts_start_len"] == 0
            for r in sent
        )
        assert result["sequences"][0]["logprobs"] == [-2.0, -3.0]
        assert "replay" not in result["sequences"][0]

        datum = _provenance_datum("r:0")
        request = types.ForwardBackwardRequest(
            model_id="m",
            seq_id=1,
            forward_backward_input=types.ForwardBackwardInput(
                data=[datum], loss_fn="ppo"
            ),
        )
        if encoding == "json":
            body = json.dumps(
                {
                    "model_id": request.model_id,
                    "seq_id": request.seq_id,
                    "forward_backward_input": serialize_operation_payload(
                        request.forward_backward_input
                    ),
                }
            ).encode()
            content_type = "application/json"
        else:
            body = forward_backward_request_to_proto(request).SerializeToString()
            content_type = "application/x-protobuf"
        _, _, _, decoded = decode_forward_backward(body, content_type)
        return await fetch_and_assemble_payload(
            decoded, store=store, session_id="sess-1"
        )

    payload = asyncio.run(sample_and_assemble())
    assert payload.loss_fn_config["sampling_temperature"] == 0.7
    row = _datum_row(payload.data[0], "ppo", 0)
    assert row["sampling_mask_offsets"].tolist() == [0, 0, 0, 2, 5]
    assert row["routed_experts"]["shape"] == [4, 2, 1]
    rows = pad_slot_rows(((0, row),), 2)
    batch = {}
    add_replay_to_train_data(batch, [r for _, r in rows])
    assert batch["rollout_routed_experts"][0].tolist() == [
        [[0], [1]],
        [[2], [3]],
        [[4], [5]],
        [[6], [7]],
    ]
    assert batch["rollout_routed_experts"][1].shape == (1, 2, 1)
    assert batch["rollout_sampling_mask_offsets"][0].tolist() == [0, 0, 0, 2, 5]
    assert batch["rollout_sampling_mask_offsets"][1].tolist() == [0, 0]


@pytest.mark.parametrize(
    "missing",
    ["routed_experts", "output_token_sampling_mask", "output_token_sampling_logprobs"],
)
def test_missing_requested_capture_is_an_error(missing):
    meta = captured()
    del meta[missing]
    with pytest.raises(ValueError):
        extract_captured_sequence(
            meta,
            [1, 2, 3],
            [5, 6],
            session_id="s",
            sequence_id="r:0",
            temperature=1.0,
            plan=CapturePlan(routed_experts=True, sampling_mask=True),
            num_layers=2,
            experts_per_token=1,
        )


@pytest.mark.parametrize("support", [[], [7], [5, 5], [5, -1], [5, True]])
def test_invalid_support_is_rejected(support):
    meta = captured()
    meta["output_token_sampling_mask"][0] = support
    with pytest.raises(ValueError):
        extract_captured_sequence(
            meta,
            [1, 2, 3],
            [5, 6],
            session_id="s",
            sequence_id="r:0",
            temperature=1.0,
            plan=CapturePlan(sampling_mask=True),
        )


def test_stop_boundary_extra_router_row_is_trimmed():
    meta = {
        "routed_experts": base64.b64encode(struct.pack("<10i", *range(10))).decode()
    }
    seq = extract_captured_sequence(
        meta,
        [1, 2, 3],
        [5, 6],
        session_id="s",
        sequence_id="r:0",
        temperature=1.0,
        plan=CapturePlan(routed_experts=True),
        num_layers=2,
        experts_per_token=1,
    )
    assert seq.routed_experts.shape == (4, 2, 1)
    with pytest.raises(ValueError, match="length"):
        extract_captured_sequence(
            {
                "routed_experts": base64.b64encode(
                    struct.pack("<10i", *range(10))
                ).decode()
            },
            [1, 2, 3],
            [5, 6],
            session_id="s",
            sequence_id="r:0",
            temperature=1.0,
            plan=CapturePlan(routed_experts=True),
            num_layers=3,
            experts_per_token=1,
        )


def test_mixed_mask_and_ordinary_datums_keep_unmasked_rows():
    store = InMemoryCaptureStore()
    seq = extract_captured_sequence(
        captured(),
        [1, 2, 3],
        [5, 6],
        session_id="s",
        sequence_id="r:0",
        temperature=1.0,
        plan=CapturePlan(sampling_mask=True),
    )

    async def assemble():
        await store.write_sequence(seq)
        return await fetch_and_assemble_payload(
            types.ForwardBackwardInput(data=[_provenance_datum("r:0")], loss_fn="ppo"),
            store=store,
            session_id="s",
        )

    payload = asyncio.run(assemble())
    row = _datum_row(payload.data[0], "ppo", 0)
    plain = {"target_len": 2}
    batch = {}
    add_replay_to_train_data(batch, [row, plain])
    assert batch["rollout_sampling_mask_offsets"][1].tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    "offsets", [[0, 0, 0, 3, 2], [1, 1, 1, 2, 5], [0, 0, 2, 5], [0, 0, 0, 2, 4]]
)
def test_invalid_training_offsets_rejected(offsets):
    datum = types.Datum(
        model_input=types.ModelInput.from_ints([1, 2, 3, 5]),
        loss_fn_inputs={
            "target_tokens": [2, 3, 5, 6],
            "advantages": [0.0, 0.0, 1.0, 1.0],
            "logprobs": [0.0, 0.0, -0.2, -0.3],
            "sampling_mask_ids": types.TensorData(
                data=[5, 7, 6, 8, 9], dtype="int64", shape=[5]
            ),
            "sampling_mask_offsets": types.TensorData(
                data=offsets, dtype="int64", shape=[len(offsets)]
            ),
        },
    )
    with pytest.raises(ValueError, match="offsets"):
        _datum_row(datum, "ppo", 0)


@pytest.mark.parametrize("unfiltered", [False, True])
def test_sampling_probabilities_roundtrip(tmp_path: Path, unfiltered: bool) -> None:
    sent = []
    store = InMemoryCaptureStore()

    def sglang(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        mask = [[5, 7], [6, 8, 9]]
        rows = [
            [math.log(0.4), math.log(0.6)],
            [math.log(0.2), math.log(0.5), math.log(0.3)],
        ]
        meta = captured()
        if unfiltered:
            meta = {
                "finish_reason": "length",
                "output_token_logprobs": [[math.log(0.4), 5], [math.log(0.2), 6]],
                "output_top_logprobs": [
                    [[math.log(0.6), 7], [math.log(0.4), 5]],
                    [[math.log(0.5), 8], [math.log(0.3), 9]],
                ],
            }
        else:
            meta["output_token_sampling_mask"] = mask
            meta["output_token_sampling_logprobs"] = rows
        return httpx.Response(
            200, json={"meta_info": meta, "text": "", "output_ids": [5, 6]}
        )

    sidecar = create_sidecar_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(sglang),
    )

    async def run() -> types.ForwardBackwardInput:
        async with (
            sidecar.router.lifespan_context(sidecar),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=sidecar), base_url="http://sidecar"
            ) as client,
        ):
            await sample_task(
                {
                    "request_id": "r",
                    "session_id": "s",
                    "capture_plan": {
                        "routed_experts": False,
                        "sampling_mask": True,
                        "sampling_probabilities": True,
                        "sampling_probabilities_mode": "top_k"
                        if unfiltered
                        else "support",
                        "use_output_top_logprobs": unfiltered,
                    },
                    "payload": {
                        "prompt": {
                            "chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]
                        },
                        "sampling_params": {
                            "max_tokens": 2,
                            "temperature": 1.0 if unfiltered else 0.7,
                        },
                        "num_samples": 1,
                    },
                },
                "http://sidecar",
                client=client,
                capture_store=store,
            )
        return await fetch_and_assemble_payload(
            types.ForwardBackwardInput(
                data=[_provenance_datum("r:0")], loss_fn="score_centered_mis"
            ),
            store=store,
            session_id="s",
        )

    payload = asyncio.run(run())
    if unfiltered:
        assert "sampling_logprobs_mode" not in sent[0]
        assert "return_sampling_mask" not in sent[0]
        assert sent[0]["top_logprobs_num"] == 32
        assert sent[0]["sampling_params"].get("top_k", -1) == -1
        assert payload.loss_fn_config and payload.loss_fn_config["head_tail"] == 1.0
    else:
        assert sent[0]["sampling_logprobs_mode"] == "support"
        assert sent[0]["return_sampling_mask"] is True
    assert "return_sampling_probabilities" not in sent[0]
    inputs = payload.data[0].loss_fn_inputs
    assert inputs["sampling_mask_logprobs"].data == pytest.approx(
        [math.log(0.6), math.log(0.4), math.log(0.5), math.log(0.3)]
        if unfiltered
        else [math.log(0.4), math.log(0.6), math.log(0.2), math.log(0.5), math.log(0.3)]
    )
    assert inputs["logprobs"].data[-2:] == pytest.approx([math.log(0.4), math.log(0.2)])
