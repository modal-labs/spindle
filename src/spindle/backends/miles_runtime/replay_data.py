"""Validate replay tensors before admitting work to distributed execution."""

from __future__ import annotations

from functools import wraps
from math import prod

import numpy as np

from spindle.backends.score_centering import has_duplicate_tokens
from spindle.stability.codec import REPLAY_FIELDS

_replay_builder = None
_sharded_package = None


def install_distribution_sharding(conversion):
    """Keep support logprobs aligned when Miles partitions a rollout batch."""
    global _sharded_package
    original = getattr(conversion, "_package_shards", None)
    if not callable(original):
        raise RuntimeError("Miles exact-support replay requires _package_shards")
    if original is _sharded_package:
        return

    @wraps(original)
    def package(args, data, partitions):
        shards = original(args, data, partitions)
        probabilities = data.get("rollout_sampling_mask_logprobs")
        if probabilities is not None:
            for shard, partition in zip(shards, partitions, strict=True):
                shard["rollout_sampling_mask_logprobs"] = [
                    probabilities[index] for index in partition
                ]
        return shards

    _sharded_package = package
    conversion._package_shards = package


def replay_row(
    inputs,
    targets: np.ndarray,
    *,
    allow_partial_support: bool = False,
) -> dict:
    row = {}
    n = len(targets)
    for name in (REPLAY_FIELDS - {"sampling_mask_logprobs"}) & inputs.keys():
        tensor = inputs[name]
        shape = list(tensor.shape or ())
        # TensorData.data materializes a Python list on every access. Keep the
        # SDK array throughout admission; older/list-backed inputs still work.
        if tensor.dtype != "int64" or tensor.sparse_crow_indices is not None:
            raise ValueError(
                f"{name} must be a dense int64 tensor with a matching shape"
            )
        if hasattr(tensor, "to_numpy_compact"):
            values = np.asarray(tensor.to_numpy_compact()).reshape(-1)
        elif hasattr(tensor, "to_numpy"):
            values = np.asarray(tensor.to_numpy()).reshape(-1)
        else:
            data = tensor.data
            if any(type(value) is not int for value in data):
                raise ValueError(
                    f"{name} must be a dense int64 tensor with a matching shape"
                )
            values = np.asarray(data).reshape(-1)
        integral = not values.size or values.dtype.kind in "iu"
        if not integral or prod(shape) != values.size:
            raise ValueError(
                f"{name} must be a dense int64 tensor with a matching shape"
            )
        if values.size and (
            values.min() < (-1 if name == "routed_experts" else 0)
            or values.max() > 2**31 - 1
        ):
            raise ValueError(f"{name} values are outside the supported int32 range")
        if name == "routed_experts":
            if len(shape) != 3 or shape[0] != n or min(shape[1:]) < 1:
                raise ValueError(
                    "routed_experts must have shape [input_tokens, layers, experts_per_token]"
                )
            # Range checks precede narrowing; admission owns the resulting array.
            route_dtype = (
                np.int16 if not values.size or values.max() <= 32767 else np.int32
            )
            row[name] = {"values": values.astype(route_dtype), "shape": shape}
        else:
            if shape != [len(values)]:
                raise ValueError(f"{name} must be one-dimensional")
            row[name] = values.astype(
                np.int32 if name == "sampling_mask_ids" else np.int64
            )
    ids, offsets = row.get("sampling_mask_ids"), row.get("sampling_mask_offsets")
    if (ids is None) != (offsets is None):
        raise ValueError(
            "sampling_mask_ids and sampling_mask_offsets must be supplied together"
        )
    if offsets is not None:
        if (
            len(offsets) != n + 1
            or offsets[0] != 0
            or offsets[-1] != len(ids)  # ty: ignore[invalid-argument-type]
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError(
                "sampling mask offsets must have input_tokens + 1 entries, start at zero, and end at the id count"
            )
        for i in np.flatnonzero(offsets[1:] > offsets[:-1]):
            support = ids[offsets[i] : offsets[i + 1]]
            if support.size == 1:
                contains = (
                    targets[i] == support[0]
                    if targets.ndim == 1
                    else np.all(targets[i] == support[0])
                )
                duplicate = False
            elif support.size <= 8:
                allowed = set(support.tolist())
                contains = (
                    targets[i] in allowed
                    if targets.ndim == 1
                    else all(target in allowed for target in targets[i])
                )
                duplicate = len(allowed) != support.size
            else:
                candidates = np.atleast_1d(targets[i])
                contains = (
                    np.any(support == candidates[0])
                    if candidates.size == 1
                    else np.isin(candidates, support).all()
                )
                duplicate = has_duplicate_tokens(support)
            if (not allow_partial_support and not contains) or duplicate:
                raise ValueError(
                    "each sampling support must contain its target and have no duplicate ids"
                    if not allow_partial_support
                    else "each sampling support must have no duplicate ids"
                )
    probabilities = inputs.get("sampling_mask_logprobs")
    if probabilities is not None:
        if (
            probabilities.dtype != "float32"
            or probabilities.sparse_crow_indices is not None
        ):
            raise ValueError(
                "sampling_mask_logprobs must be a dense one-dimensional float32 tensor"
            )
        values = np.asarray(probabilities.to_numpy()).reshape(-1)
        shape = list(probabilities.shape or ())
        if (
            shape != [len(values)]
            or not np.isfinite(values).all()
            or np.any(values > 0)
        ):
            raise ValueError(
                "sampling_mask_logprobs must be a dense one-dimensional float32 tensor"
            )
        row["sampling_mask_logprobs"] = values.astype(np.float32)
    return row


def validate_row_limits(
    slot_rows, *, vocab_size: int | None, max_tokens: int | None
) -> None:
    """Check token IDs and datum length before dispatching to any GPU rank."""
    for _, row in slot_rows:
        tokens = row.get("target_len", 0)
        if max_tokens is not None and tokens > max_tokens:
            raise ValueError(
                f"a datum has {tokens} tokens; this deployment trains "
                f"at most {max_tokens} per datum"
            )
        if vocab_size is None:
            continue
        for name in ("target_tokens", "tokens", "sampling_mask_ids"):
            values = np.asarray(row.get(name, ()))
            if values.size and (values.min() < 0 or values.max() >= vocab_size):
                field = "model_input" if name == "tokens" else name
                raise ValueError(
                    f"{field} token IDs must be below the model's vocabulary size "
                    f"({vocab_size})"
                )


def validate_routed_experts(
    slot_rows, *, num_layers: int, num_experts: int | None, topk: int, moe_layer_freq=1
) -> None:
    """Check model-specific route constraints before dispatching to any GPU rank.

    replay_row owns tensor encoding and token alignment. Here the resolved Miles
    model dimensions determine which layer streams and expert IDs are legal.
    """
    for _, datum in slot_rows:
        if "routed_experts" not in datum:
            continue
        if num_experts is None or num_experts <= 0:
            raise ValueError("routed_experts requires an MoE model")
        routes = datum["routed_experts"]
        if routes["shape"][1:] != [num_layers, topk]:
            raise ValueError(
                f"routed_experts must have {num_layers} layers and {topk} experts per token"
            )
        if moe_layer_freq is None:
            moe_layer_freq = 1
        if isinstance(moe_layer_freq, int):
            if moe_layer_freq < 1:
                raise ValueError("moe_layer_freq must be positive")
            active_layers = np.arange(num_layers) % moe_layer_freq == 0
        else:
            active_layers = np.asarray(moe_layer_freq, dtype=bool)
            if active_layers.shape != (num_layers,):
                raise ValueError("moe_layer_freq must have num_layers entries")
        if not active_layers.any():
            raise ValueError("routed_experts requires an MoE model")
        # SGLang leaves dense-layer slots zero-filled. They are not routes, and
        # Miles selects only MoE streams using this same model layer layout.
        # Validate one datum at a time to bound temporary memory on long batches.
        values = np.asarray(routes["values"]).reshape(routes["shape"])
        values = values[:, active_layers, :]
        if np.any(values >= num_experts):
            raise ValueError(
                f"routed_experts IDs must be below the model's expert count ({num_experts})"
            )
        padding = values == -1
        fully_padded = padding.all(axis=-1)
        if np.any(padding.any(axis=-1) & ~fully_padded):
            raise ValueError(
                "routed_experts padding must fill the entire top-k row with -1"
            )
        sorted_values = np.sort(values, axis=-1)
        duplicates = (sorted_values[..., 1:] == sorted_values[..., :-1]).any(axis=-1)
        if np.any(duplicates & ~fully_padded):
            raise ValueError(
                "routed_experts IDs must be distinct within each top-k row"
            )


def _miles_route_dtype(runtime) -> np.dtype:
    """Use int16 only when the installed Miles runtime explicitly advertises int16 routes."""
    dtypes = vars(runtime).get("ROLLOUT_DATA_TENSOR_DTYPES")
    if not isinstance(dtypes, dict):
        try:
            # Optional GPU-only Miles package; absent in CPU tests.
            from miles.ray.rollout.train_data_conversion import (
                ROLLOUT_DATA_TENSOR_DTYPES,
            )

            dtypes = ROLLOUT_DATA_TENSOR_DTYPES
        except ImportError:
            dtypes = None
    if isinstance(dtypes, dict) and dtypes.get("rollout_routed_experts") == "int16":
        return np.dtype(np.int16)
    return np.dtype(np.int32)


def add_replay_to_train_data(
    train_data: dict,
    datums: list[dict],
    *,
    route_dtype: np.dtype | type | None = None,
) -> None:
    routes = [datum.get("routed_experts") for datum in datums]
    if any(r is not None for r in routes):
        if not all(r is not None for r in routes):
            raise ValueError(
                "router replay must be supplied for every datum in a batch"
            )
        target_dtype = np.dtype(np.int32 if route_dtype is None else route_dtype)
        if any(np.asarray(r["values"]).dtype == np.int32 for r in routes):
            target_dtype = np.dtype(np.int32)
        train_data["rollout_routed_experts"] = [
            np.asarray(r["values"], dtype=target_dtype).reshape(r["shape"])
            for r in routes
        ]
    if any("sampling_mask_ids" in d for d in datums):
        train_data["rollout_sampling_mask_ids"] = [
            np.asarray(d.get("sampling_mask_ids", []), dtype=np.int32) for d in datums
        ]
        train_data["rollout_sampling_mask_offsets"] = [
            np.asarray(
                d["sampling_mask_offsets"]
                if "sampling_mask_offsets" in d
                else np.zeros(d["target_len"] + 1, dtype=np.int64),
                dtype=np.int64,
            )
            for d in datums
        ]
    if any("sampling_mask_logprobs" in datum for datum in datums):
        train_data["rollout_sampling_mask_logprobs"] = [
            np.asarray(datum.get("sampling_mask_logprobs", []), dtype=np.float32)
            for datum in datums
        ]


def install_bridge_replay(runtime) -> None:
    global _replay_builder
    original = runtime._build_train_data
    if original is _replay_builder:
        return

    route_dtype = _miles_route_dtype(runtime)

    def build(slot_datums):
        result = original(slot_datums)
        add_replay_to_train_data(
            result,
            [datum for _, datum in slot_datums],
            route_dtype=route_dtype,
        )
        return result

    _replay_builder = build
    runtime._build_train_data = build
    spec = vars(runtime).get("ROLLOUT_DATA_VALUE_SPEC")
    if (
        isinstance(spec, dict)
        and "rollout_sampling_mask_ids" in spec
        and "rollout_sampling_mask_logprobs" not in spec
    ):
        spec["rollout_sampling_mask_logprobs"] = spec["rollout_sampling_mask_ids"]
