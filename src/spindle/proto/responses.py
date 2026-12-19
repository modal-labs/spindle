"""Encode completed results for SDKs that request protobuf responses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite, prod
import struct
from typing import Any

import numpy as np
from tinker import ForwardBackwardOutput

from spindle.proto import tinker_public_pb2 as pb
from spindle.tensor_data import raw_sparse_col, raw_sparse_crow, raw_tensor_values

PROTOBUF_MEDIA_TYPE = "application/x-protobuf"


@dataclass(frozen=True, slots=True)
class EncodedResult:
    """A completed result already in the SDK's protobuf wire format."""

    body: bytes

    def to_json(self) -> dict[str, Any]:
        return decode_forward_backward(self.body)


_DTYPES = {"float32": ("<f4", pb.DTYPE_FLOAT32), "int64": ("<i8", pb.DTYPE_INT64)}
_NUMPY_DTYPES = {pb.DTYPE_FLOAT32: ("<f4", "float32"), pb.DTYPE_INT64: ("<i8", "int64")}


def _start_fb_message(
    loss_fn_output_type: str, metrics: Mapping[str, object]
) -> pb.ForwardBackwardOutput | None:
    float_metrics: dict[str, float] = {}
    for key, value in metrics.items():
        if type(value) is not float:
            return None
        if not isfinite(value):
            raise ValueError("forward/backward metrics contain non-finite values")
        float_metrics[key] = value
    return pb.ForwardBackwardOutput(
        loss_fn_output_type=loss_fn_output_type, metrics=float_metrics
    )


def _pack_fb_field(
    record: pb.LossFnOutput,
    name: str,
    raw: object,
    declared_dtype: str,
    shape: object,
    *,
    allow_nd_array: bool = False,
) -> bool:
    if (
        declared_dtype not in _DTYPES
        or not isinstance(shape, (list, tuple))
        or not shape
    ):
        return False
    dtype, proto_dtype = _DTYPES[declared_dtype]
    exact = (
        raw.reshape(-1)
        if allow_nd_array and isinstance(raw, np.ndarray)
        else np.asarray(raw)
    )
    kinds = "f" if declared_dtype == "float32" else "iu"
    if exact.ndim != 1 or (exact.size and exact.dtype.kind not in kinds):
        return False
    if exact.dtype.kind == "f" and not np.isfinite(exact).all():
        raise ValueError("forward/backward outputs contain non-finite values")
    target_dtype = np.dtype(dtype)
    if exact.dtype == target_dtype:
        values = np.ascontiguousarray(exact)
    else:
        values = np.ascontiguousarray(exact, dtype=target_dtype)
        if not np.array_equal(values, exact):
            return False
    if (
        any(type(dim) is not int or dim < 0 for dim in shape)
        or prod(shape) != values.size
        or (len(shape) > 1 and 0 in shape)
    ):
        return False
    data = values.tobytes()
    field = record.fields[name]
    field.data = data
    field.offsets = struct.pack("<qq", 0, len(data))
    field.dtype = proto_dtype
    field.trailing_shape.extend(shape[1:])
    return True


def encode_forward_backward_exact(result: object) -> EncodedResult | None:
    """Encode a forward/backward result if protobuf preserves its JSON form exactly."""
    if not isinstance(result, dict) or set(result) != {
        "loss_fn_output_type",
        "loss_fn_outputs",
        "metrics",
    }:
        return None
    message = _start_fb_message(result["loss_fn_output_type"], result["metrics"])
    if message is None:
        return None
    for datum in result["loss_fn_outputs"]:
        record = message.loss_fn_outputs.add(num_datums=1)
        for name, tensor in datum.items():
            if set(tensor) != {"data", "dtype", "shape"}:
                return None
            if not _pack_fb_field(
                record, name, tensor["data"], tensor["dtype"], tensor["shape"]
            ):
                return None
    return EncodedResult(message.SerializeToString())


def encode_forward_backward_output(
    output: ForwardBackwardOutput,
) -> EncodedResult | None:
    """Encode a ForwardBackwardOutput directly from backing NumPy arrays without `.tolist()`."""
    message = _start_fb_message(output.loss_fn_output_type, output.metrics)
    if message is None:
        return None
    for datum in output.loss_fn_outputs:
        record = message.loss_fn_outputs.add(num_datums=1)
        for name, tensor in datum.items():
            if (
                raw_sparse_crow(tensor) is not None
                or raw_sparse_col(tensor) is not None
            ):
                return None
            if not _pack_fb_field(
                record,
                name,
                raw_tensor_values(tensor),
                tensor.dtype,
                tensor.shape,
                allow_nd_array=True,
            ):
                return None
    return EncodedResult(message.SerializeToString())


def decode_forward_backward(body: bytes) -> dict[str, Any]:
    """JSON form of a result from ``encode_forward_backward_exact``."""
    message = pb.ForwardBackwardOutput.FromString(body)
    outputs = []
    for record in message.loss_fn_outputs:
        datum = {}
        for name, tensor in record.fields.items():
            dtype, label = _NUMPY_DTYPES[tensor.dtype]
            values = np.frombuffer(tensor.data, dtype=dtype)
            trailing = list(tensor.trailing_shape)
            datum[name] = {
                "data": values.tolist(),
                "dtype": label,
                "shape": [
                    values.size // prod(trailing) if trailing else values.size,
                    *trailing,
                ],
            }
        outputs.append(datum)
    return {
        "loss_fn_output_type": message.loss_fn_output_type,
        "loss_fn_outputs": outputs,
        "metrics": dict(message.metrics),
    }


def encode_result(result: dict[str, Any]) -> bytes | None:
    if "loss_fn_outputs" in result:
        message = pb.ForwardBackwardOutput(
            loss_fn_output_type=result["loss_fn_output_type"],
            metrics=result.get("metrics", {}),
        )
        # One record per datum supports different trailing shapes between rows.
        # num_datums also preserves rows whose output fields are all empty.
        for datum in result["loss_fn_outputs"]:
            record = message.loss_fn_outputs.add(num_datums=1)
            for name, tensor in datum.items():
                dtype, proto_dtype = {
                    "float32": ("<f4", pb.DTYPE_FLOAT32),
                    "int64": ("<i8", pb.DTYPE_INT64),
                }[tensor["dtype"]]
                values = np.asarray(tensor["data"], dtype=dtype)
                shape = tensor.get("shape") or [values.size]
                if tensor.get("sparse_crow_indices") is not None:
                    # BatchedTensor has no CSR representation.
                    rows = tensor["sparse_crow_indices"]
                    cols = tensor["sparse_col_indices"]
                    dense = np.zeros((len(rows) - 1, shape[-1]), dtype=dtype)
                    for row, (start, end) in enumerate(pairwise(rows)):
                        np.add.at(dense[row], cols[start:end], values[start:end])
                    values = dense
                data = values.tobytes()
                record.fields[name].CopyFrom(
                    pb.BatchedTensor(
                        data=data,
                        offsets=np.asarray([0, len(data)], dtype="<i8").tobytes(),
                        dtype=proto_dtype,
                        trailing_shape=shape[1:],
                    )
                )
        return message.SerializeToString()
    if "sequences" in result:
        message = pb.SampleResponse(
            prompt_cache_hit_tokens=result.get("prompt_cache_hit_tokens", 0),
        )
        for sequence in result["sequences"]:
            item = message.sequences.add(
                stop_reason={
                    "stop": pb.STOP_REASON_STOP,
                    "length": pb.STOP_REASON_LENGTH,
                }[sequence["stop_reason"]],
                tokens=np.asarray(sequence["tokens"], dtype="<i4").tobytes(),
            )
            if sequence.get("logprobs") is not None:
                item.logprobs = np.asarray(sequence["logprobs"], dtype="<f4").tobytes()
        if result.get("prompt_logprobs") is not None:
            message.prompt_logprobs = np.asarray(
                result["prompt_logprobs"], dtype="<f4"
            ).tobytes()
        if result.get("topk_prompt_logprobs") is not None:
            rows = result["topk_prompt_logprobs"]
            k = max((len(row or ()) for row in rows), default=0)
            tokens = np.zeros((len(rows), k), dtype="<i4")
            logprobs = np.full((len(rows), k), -99999.0, dtype="<f4")
            for i, row in enumerate(rows):
                for j, (token, logprob) in enumerate(row or ()):
                    tokens[i, j], logprobs[i, j] = token, logprob
            message.topk_prompt_logprobs.CopyFrom(
                pb.TopkLogprobs(
                    token_ids=tokens.tobytes(),
                    logprobs=logprobs.tobytes(),
                    length=len(rows),
                    k=k,
                )
            )
        return message.SerializeToString()
    return None
