from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np
from tinker import ModelInput
from tinker.types._pydantic_types.tensor_data import TensorData
from tinker.types.forward_backward_input import ForwardBackwardInput
from tinker.types.provenance_spans import PromptProvenanceSpan, SampledProvenanceSpan

from spindle.proto import tinker_public_pb2
from spindle.tensor_data import ArrayTensorData

from .api import OperationKind
from .operations import DatumWithProvenance, OperationPayload, parse_operation_payload

_ENVELOPE_FIELDS = {"model_id", "seq_id", "type"}
_PROTO_DTYPES = {
    "DTYPE_FLOAT32": ("f", "float32"),
    "DTYPE_INT64": ("q", "int64"),
}


def decode_forward_backward(
    body: bytes,
    content_type: str,
) -> tuple[str, int, OperationKind, ForwardBackwardInput]:
    if content_type.startswith("application/x-protobuf"):
        message = tinker_public_pb2.ForwardBackwardRequest()
        message.ParseFromString(body)
        kind = (
            OperationKind.FORWARD
            if message.forward_only
            else OperationKind.FORWARD_BACKWARD
        )
        payload = ForwardBackwardInput(
            data=[_decode_proto_datum(item) for item in message.data],  # ty: ignore[invalid-argument-type]
            loss_fn=message.loss_fn,
            loss_fn_config=_read_loss_fn_config(message),
        )
        model_id, seq_id = _identity(
            {"model_id": message.model_id, "seq_id": message.seq_id}, kind
        )
        return model_id, seq_id, kind, payload

    request = json.loads(body)
    request = _merge_nested_input(request, "forward_backward_input")
    model_id, seq_id = _identity(request, OperationKind.FORWARD_BACKWARD)
    payload = parse_operation_payload(
        OperationKind.FORWARD_BACKWARD,
        _payload(request),
    )
    assert isinstance(payload, ForwardBackwardInput)
    return model_id, seq_id, OperationKind.FORWARD_BACKWARD, payload


def _read_loss_fn_config(
    message: tinker_public_pb2.ForwardBackwardRequest,
) -> dict[str, float] | None:
    # Read loss_fn_config_v2 when present because Tinker SDK 0.26 and later
    # write string values only there and expect servers to prefer it.
    if not message.loss_fn_config_v2:
        return dict(message.loss_fn_config) or None
    config = {}
    for key, value in message.loss_fn_config_v2.items():
        if value.WhichOneof("value") != "number":
            raise ValueError(f"loss_fn_config value for {key} must be a number")
        config[key] = value.number
    return config


def decode_json_operation(
    kind: OperationKind,
    request: Mapping[str, object],
) -> tuple[str, int, OperationPayload]:
    raw = dict(request)
    if kind == OperationKind.FORWARD:
        raw = _merge_nested_input(raw, "forward_input")
    model_id, seq_id = _identity(raw, kind)
    return model_id, seq_id, parse_operation_payload(kind, _payload(raw))


def _merge_nested_input(
    request: Mapping[str, object],
    field: str,
) -> dict[str, object]:
    merged = dict(request)
    nested = merged.pop(field, None)
    if not isinstance(nested, Mapping):
        raise ValueError(f"{field} must be an object")
    envelope = sorted(_ENVELOPE_FIELDS & nested.keys())
    if envelope:
        raise ValueError(
            f"{field} must not contain envelope fields: {', '.join(envelope)}"
        )
    merged.update(nested)
    return merged


def _identity(
    request: Mapping[str, object],
    kind: OperationKind,
) -> tuple[str, int]:
    model_id = request.get("model_id")
    seq_id = request.get("seq_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"{kind.value} requires model_id and seq_id")
    if isinstance(seq_id, bool) or not isinstance(seq_id, int) or seq_id <= 0:
        raise ValueError(f"{kind.value} requires model_id and seq_id")
    return model_id, seq_id


def _payload(request: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in request.items() if key not in _ENVELOPE_FIELDS}


def _decode_proto_datum(value) -> DatumWithProvenance:
    model_spans = _decode_proto_spans(value.model_input_spans)
    loss_spans = _decode_proto_spans(value.loss_fn_input_spans)
    return DatumWithProvenance(
        model_input=_decode_proto_model_input(value.model_input),
        loss_fn_inputs={
            name: _decode_proto_tensor(tensor)
            for name, tensor in value.loss_fn_inputs.items()
        },
        model_input_spans=model_spans,
        loss_fn_input_spans=loss_spans,
    )


def _decode_proto_spans(
    spans,
) -> list[PromptProvenanceSpan | SampledProvenanceSpan] | None:
    if not spans:
        return None
    result: list[PromptProvenanceSpan | SampledProvenanceSpan] = []
    for item in spans:
        kind = item.WhichOneof("span")
        if kind == "prompt_tokens":
            arm = item.prompt_tokens
            result.append(
                PromptProvenanceSpan(
                    sequence_id=arm.sequence_id,
                    offset=int(arm.offset),
                    length=int(arm.length),
                )
            )
        elif kind == "sampled_tokens":
            arm = item.sampled_tokens
            result.append(
                SampledProvenanceSpan(
                    sequence_id=arm.sequence_id,
                    offset=int(arm.offset),
                    length=int(arm.length),
                )
            )
        else:
            raise ValueError("unsupported protobuf provenance span")
    return result


def _decode_proto_model_input(value) -> ModelInput:
    chunks = []
    for chunk in value:
        kind = chunk.WhichOneof("chunk")
        if kind == "encoded_text":
            chunks.append(
                {
                    "type": "encoded_text",
                    "tokens": _decode_values(chunk.encoded_text.tokens, "i"),
                }
            )
        elif kind == "image":
            image = chunk.image
            chunks.append(
                {
                    "type": "image",
                    "data": image.data,
                    "format": image.format,
                    "expected_tokens": image.expected_tokens
                    if image.HasField("expected_tokens")
                    else None,
                }
            )
        elif kind == "dmel":
            chunks.append({"type": "dmel", "dmel": chunk.dmel.dmel})
        else:
            raise ValueError("unsupported protobuf model input chunk")
    return ModelInput.model_validate({"chunks": chunks})


def _decode_proto_tensor(value) -> TensorData:
    dtype_value = tinker_public_pb2.DType.Name(value.dtype)
    try:
        item_format, dtype = _PROTO_DTYPES[dtype_value]
    except KeyError:
        raise ValueError(f"unsupported protobuf tensor dtype: {dtype_value}") from None
    # Repeated protobuf fields have no presence bit; empty means infer shape.
    shape = list(value.shape) or None
    if value.WhichOneof("encoding") == "sparse_csr":
        sparse = value.sparse_csr
        return ArrayTensorData.from_array(
            _decode_array(sparse.values, item_format),
            dtype=dtype,
            shape=shape,
            sparse_crow_indices=_decode_array(sparse.crow_indices, "q"),
            sparse_col_indices=_decode_array(sparse.col_indices, "q"),
        )
    return ArrayTensorData.from_array(
        _decode_array(value.dense, item_format),
        dtype=dtype,
        shape=shape,
    )


def _decode_array(raw: bytes, item_format: str) -> np.ndarray:
    dtype = np.dtype(f"<{item_format}")
    if len(raw) % dtype.itemsize:
        raise ValueError("protobuf tensor data has invalid byte length")
    return np.frombuffer(raw, dtype=dtype).copy()


def _decode_values(raw: bytes, item_format: str) -> list[int | float]:
    return _decode_array(raw, item_format).tolist()
