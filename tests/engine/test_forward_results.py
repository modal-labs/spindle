import asyncio
import json

import httpx
import numpy as np
import pytest
from tinker import ForwardBackwardOutput, ModelInput, TensorData
from tinker.proto import tinker_public_pb2 as pb
from tinker.types._pydantic_types.datum import Datum as PydanticDatum
from tinker.types._pydantic_types.tensor_data import (
    TensorData as PydanticTensorData,
)
from tinker.types.forward_backward_input import ForwardBackwardInput

from spindle.control_plane.http import create_control_plane_app
from spindle.control_plane.service import FutureResolution, FutureResolutionStatus
from spindle.engine import Engine, FutureStatus
from spindle.engine.backend_http import HttpBackendClient, create_backend_app
from spindle.engine.http import HttpEngineClient, create_engine_app
from spindle.engine.spmd import _serialize_forward_output
from spindle.engine.training_transport import (
    decode_results,
    encode_payload,
    encode_results,
)
from spindle.proto.responses import (
    EncodedResult,
    encode_forward_backward_exact,
    encode_forward_backward_output,
    encode_result,
)
from spindle.tensor_data import ArrayTensorData
from tests.control_plane.test_http import DEFINITIONS
from tests.support import EchoExecutor

MODEL_SPEC = {"base_model": "test/model", "parameterization": "full"}


def forward_result(*lengths: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    records = []
    for length in lengths:
        logprobs = (-rng.random(length)).astype(np.float32).tolist()
        loss = float(np.float32(-sum(logprobs)))
        records.append(
            {
                "loss:sum": {"data": [loss], "dtype": "float32", "shape": [1]},
                "logprobs": {"data": logprobs, "dtype": "float32", "shape": [length]},
            }
        )
    return {
        "loss_fn_output_type": "ArrayRecord",
        "loss_fn_outputs": records,
        "metrics": {"loss:sum": 1.25, "tokens:sum": float(sum(lengths))},
    }


def test_exact_encoding_round_trips_and_matches_frontend_encoding():
    result = forward_result(5, 0, 3)
    encoded = encode_forward_backward_exact(result)
    assert encoded is not None
    assert encoded.to_json() == result
    assert pb.ForwardBackwardOutput.FromString(encoded.body) == (
        pb.ForwardBackwardOutput.FromString(encode_result(result))
    )


def test_direct_output_encoding_matches_dict_encoding_for_multi_target() -> None:
    rng = np.random.default_rng(7)
    arr = (-rng.random((4, 8))).astype(np.float32)
    output = ForwardBackwardOutput(
        loss_fn_output_type="ArrayRecord",
        loss_fn_outputs=[
            {
                "loss:sum": TensorData(data=[1.5], dtype="float32", shape=[1]),
                "logprobs": TensorData.from_numpy(arr),
            }
        ],
        metrics={"loss:sum": 1.5, "tokens:sum": 4.0},
    )
    direct = encode_forward_backward_output(output)
    via_dict = encode_forward_backward_exact(_serialize_forward_output(output))
    assert direct is not None
    assert via_dict is not None
    assert direct.body == via_dict.body
    assert encode_results((direct,)) == encode_results((via_dict,))

    sparse_arr = ArrayTensorData.from_array(
        np.array([1.0], dtype=np.float32),
        dtype="float32",
        shape=[2, 2],
        sparse_crow_indices=np.array([0, 1, 1], dtype=np.int64),
        sparse_col_indices=np.array([0], dtype=np.int64),
    )
    reject_tensors = [
        sparse_arr,
        PydanticTensorData(data=[0.1, -0.5], dtype="float32", shape=[2]),
        PydanticTensorData(data=[0, 1], dtype="float32", shape=[2]),
        PydanticTensorData(data=[1.5, 2.5], dtype="int64", shape=[2]),
        PydanticTensorData(data=[1.0, 2.0], dtype="float32", shape=[3]),
        TensorData(data=[1.0, 2.0], dtype="float32", shape=None),
    ]
    for bad_td in reject_tensors:
        rejected = ForwardBackwardOutput(
            loss_fn_output_type="ArrayRecord",
            loss_fn_outputs=[{"logprobs": bad_td}],
            metrics={"loss:sum": 1.0},
        )
        assert encode_forward_backward_output(rejected) is None
    # Sparse ArrayTensorData stayed lazy without triggering .tolist().
    assert sparse_arr.__dict__.get("_sparse_crow_array") is not None

    bad_output = ForwardBackwardOutput(
        loss_fn_output_type="ArrayRecord",
        loss_fn_outputs=[
            {
                "logprobs": TensorData.from_numpy(
                    np.array([float("nan")], dtype=np.float32)
                )
            }
        ],
        metrics={"loss:sum": 1.0},
    )
    with pytest.raises(ValueError, match="non-finite"):
        encode_forward_backward_output(bad_output)


def test_array_tensor_data_equality_exclude_unset_and_empty_int64_fingerprint() -> None:
    a1 = ArrayTensorData.from_array(
        np.array([1, 2, 3], dtype=np.int64), dtype="int64", shape=[3]
    )
    a2 = ArrayTensorData.from_array(
        np.array([1, 2, 3], dtype=np.int64), dtype="int64", shape=[3]
    )
    p1 = PydanticTensorData(data=[1, 2, 3], dtype="int64", shape=[3])
    assert a1 == a2
    assert a1 == p1
    assert p1 == a1
    arr2d = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    a2d = ArrayTensorData.from_array(arr2d, dtype="float32", shape=[2, 2])
    pub2d = TensorData.from_numpy(arr2d)
    assert a2d == pub2d
    assert pub2d == a2d
    dumped = a1.model_dump(exclude_unset=True)
    assert dumped == {"data": [1, 2, 3], "dtype": "int64", "shape": [3]}

    empty_json = ForwardBackwardInput(
        data=[
            PydanticDatum.model_construct(
                model_input=ModelInput.from_ints([1, 2]),
                loss_fn_inputs={
                    "sampling_mask_ids": PydanticTensorData(
                        data=[], dtype="int64", shape=[0]
                    )
                },
            )
        ],
        loss_fn="cross_entropy",
    )
    empty_proto = ForwardBackwardInput(
        data=[
            PydanticDatum.model_construct(
                model_input=ModelInput.from_ints([1, 2]),
                loss_fn_inputs={
                    "sampling_mask_ids": ArrayTensorData.from_array(
                        np.empty(0, dtype=np.int64), dtype="int64", shape=[0]
                    )
                },
            )
        ],
        loss_fn="cross_entropy",
    )
    assert encode_payload(empty_proto) == encode_payload(empty_json)


def _with(result: dict, **tensor) -> dict:
    result["loss_fn_outputs"][0]["logprobs"].update(tensor)
    return result


@pytest.mark.parametrize(
    "result",
    [
        _with(forward_result(2), data=[0.1, -0.5]),
        _with(forward_result(2), data=[0, 1]),
        _with(forward_result(2), sparse_crow_indices=[0, 2]),
        _with(forward_result(2), dtype="int64", data=[1.0, 2.0]),
        _with(forward_result(2), shape=[3]),
        {**forward_result(2), "metrics": {"tokens:sum": 2}},
        {"type": "save_weights", "path": "/checkpoints/a"},
    ],
)
def test_results_that_protobuf_would_change_stay_json(result):
    assert encode_forward_backward_exact(result) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "result",
    [
        lambda value: _with(forward_result(2), data=[0.1, value]),
        lambda value: {**forward_result(2), "metrics": {"loss:sum": value}},
        lambda value: {"model_id": "model-a", "value": value},
    ],
)
def test_non_finite_results_are_rejected(result, value):
    with pytest.raises(ValueError):
        encode_results((result(value),))


def test_result_frames_mix_protobuf_and_json():
    exact, other = forward_result(4), {"model_id": "model-a", "value": 0.1}
    results, telemetry = decode_results(encode_results((exact, other), {"gpu_s": 1.5}))
    assert isinstance(results[0], EncodedResult)
    assert results[0].to_json() == exact
    assert results[1] == other
    assert telemetry == {"gpu_s": 1.5}


class ForwardExecutor(EchoExecutor):
    async def execute_forward_backward_batch(self, executions):
        return tuple(
            forward_result(3, 2, seed=index) for index, _ in enumerate(executions)
        )


def _forward_body(model_id: str, seq_id: int) -> bytes:
    return json.dumps(
        {
            "model_id": model_id,
            "seq_id": seq_id,
            "forward_backward_input": {
                "data": [
                    {"model_input": {"chunks": [{"tokens": [1]}]}, "loss_fn_inputs": {}}
                ],
                "loss_fn": "cross_entropy",
            },
        }
    ).encode()


def test_engine_forwards_encoded_results_from_backend_to_frontend():
    async def run() -> None:
        backend = HttpBackendClient(
            "http://backend",
            transport=httpx.ASGITransport(app=create_backend_app(ForwardExecutor())),
        )
        engine = Engine(backend)
        await engine.accept_model("model-a", MODEL_SPEC)
        await engine.forward_backward(_forward_body("model-a", 1), "application/json")
        local = await engine.retrieve_future("model-a:1", timeout=2.0)
        assert isinstance(local.result, EncodedResult)

        client = HttpEngineClient(
            "http://engine",
            transport=httpx.ASGITransport(app=create_engine_app(engine)),
        )
        state = await client.retrieve_future("model-a:1", timeout=2.0)
        assert state.status == FutureStatus.COMPLETE
        assert state.result == local.result
        assert state.result.to_json() == forward_result(3, 2)
        await client.close()
        await backend.close()

    asyncio.run(run())


@pytest.mark.parametrize("accept_protobuf", [False, True])
def test_frontend_serves_encoded_results_in_either_format(accept_protobuf):
    result = forward_result(6, 1)
    encoded = encode_forward_backward_exact(result)

    class Plane:
        async def retrieve(self, request_id, timeout):
            return FutureResolution(
                request_id, FutureResolutionStatus.COMPLETE, encoded
            )

    async def run():
        async with httpx.AsyncClient(
            base_url="http://frontend",
            transport=httpx.ASGITransport(
                app=create_control_plane_app(Plane(), DEFINITIONS)
            ),
        ) as client:
            response = await client.post(
                "/api/v1/retrieve_future",
                json={"request_id": "a:1"},
                headers={"Accept": "application/x-protobuf"} if accept_protobuf else {},
            )
        assert response.status_code == 200
        if accept_protobuf:
            assert response.headers["content-type"] == "application/x-protobuf"
            assert response.content == encoded.body
        else:
            assert response.json() == result

    asyncio.run(run())
