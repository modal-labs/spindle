"""NumPy-backed TensorData avoiding Python list materialization across UDS hops."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import SerializerFunctionWrapHandler, model_serializer
from tinker import TensorData as PublicTensorData
from tinker.types._pydantic_types.tensor_data import TensorData

type AnyTensorData = TensorData | PublicTensorData

if TYPE_CHECKING:
    import torch

_DECLARED_NP_DTYPES = {"int64": np.int64, "float32": np.float32}

_LAZY_FIELDS = (
    ("data", "_array"),
    ("sparse_crow_indices", "_sparse_crow_array"),
    ("sparse_col_indices", "_sparse_col_array"),
)


def _seq_equal(left: object, right: object) -> bool:
    if left is None or right is None:
        return left is right
    a = np.asarray(left).reshape(-1)
    b = np.asarray(right).reshape(-1)
    return a.shape == b.shape and bool(np.array_equal(a, b))


class ArrayTensorData(TensorData):
    """TensorData backed by contiguous NumPy arrays until list fields are accessed."""

    @classmethod
    def from_array(
        cls,
        values: np.ndarray,
        *,
        dtype: str,
        shape: list[int] | None = None,
        sparse_crow_indices: list[int] | np.ndarray | None = None,
        sparse_col_indices: list[int] | np.ndarray | None = None,
    ) -> ArrayTensorData:
        flat = np.ascontiguousarray(values).reshape(-1)
        crow_arr = (
            np.ascontiguousarray(sparse_crow_indices, dtype=np.int64).reshape(-1)
            if isinstance(sparse_crow_indices, np.ndarray)
            else None
        )
        col_arr = (
            np.ascontiguousarray(sparse_col_indices, dtype=np.int64).reshape(-1)
            if isinstance(sparse_col_indices, np.ndarray)
            else None
        )
        fields_set = {"data", "dtype"}
        if shape is not None:
            fields_set.add("shape")
        if sparse_crow_indices is not None:
            fields_set.add("sparse_crow_indices")
        if sparse_col_indices is not None:
            fields_set.add("sparse_col_indices")
        instance = cls.model_construct(
            _fields_set=fields_set,
            dtype=dtype,
            shape=shape,
            sparse_crow_indices=None if crow_arr is not None else sparse_crow_indices,
            sparse_col_indices=None if col_arr is not None else sparse_col_indices,
        )
        # Defer Python list conversion until a field is explicitly read.
        instance.__dict__.pop("data", None)
        if crow_arr is not None:
            instance.__dict__.pop("sparse_crow_indices", None)
        if col_arr is not None:
            instance.__dict__.pop("sparse_col_indices", None)
        object.__setattr__(instance, "_array", flat)
        object.__setattr__(instance, "_sparse_crow_array", crow_arr)
        object.__setattr__(instance, "_sparse_col_array", col_arr)
        return instance

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (TensorData, PublicTensorData)):
            return NotImplemented
        return (
            self.dtype == other.dtype
            and self.shape == other.shape
            and _seq_equal(raw_tensor_values(self), raw_tensor_values(other))
            and _seq_equal(raw_sparse_crow(self), raw_sparse_crow(other))
            and _seq_equal(raw_sparse_col(self), raw_sparse_col(other))
        )

    def __getattr__(self, name: str) -> object:
        for field_name, attr_name in _LAZY_FIELDS:
            if name == field_name:
                arr = self.__dict__.get(attr_name)
                if arr is None:
                    return [] if field_name == "data" else None
                values = arr.tolist()
                self.__dict__[field_name] = values
                # Once materialized as a mutable Python list, drop the backing array.
                object.__setattr__(self, attr_name, None)
                return values
        return super().__getattr__(name)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        for field_name, attr_name in _LAZY_FIELDS:
            if field_name not in self.__dict__:
                arr = self.__dict__.get(attr_name)
                if arr is not None:
                    self.__dict__[field_name] = arr.tolist()
                    object.__setattr__(self, attr_name, None)
                elif field_name == "data":
                    self.__dict__["data"] = []
        return handler(self)

    def _has_sparse_crow(self) -> bool:
        if "sparse_crow_indices" in self.__dict__:
            return self.__dict__["sparse_crow_indices"] is not None
        return self.__dict__.get("_sparse_crow_array") is not None

    def to_numpy_compact(self) -> np.ndarray:
        """Zero-copy NumPy view preserving compact wire dtype (e.g. int16/int32)."""
        if self._has_sparse_crow():
            return super().to_numpy()
        arr = self.__dict__.get("_array")
        if arr is None:
            return super().to_numpy()
        return arr.reshape(self.shape) if self.shape is not None else arr

    def to_numpy(self) -> np.ndarray:
        if self._has_sparse_crow():
            return super().to_numpy()
        arr = self.__dict__.get("_array")
        if arr is None:
            return super().to_numpy()
        target = _DECLARED_NP_DTYPES.get(self.dtype, arr.dtype)
        converted = arr.astype(target, copy=False)
        return converted.reshape(self.shape) if self.shape is not None else converted

    def to_torch(self) -> torch.Tensor:
        if self._has_sparse_crow() or self.__dict__.get("_array") is None:
            return super().to_torch()
        # GPU-only dependency; CPU tests do not install torch.
        import torch

        return torch.from_numpy(np.ascontiguousarray(self.to_numpy()))


def raw_tensor_values(
    tensor: AnyTensorData,
) -> np.ndarray | list[int] | list[float]:
    """Read backing values array without forcing a Python-list roundtrip."""
    state = getattr(tensor, "__dict__", {})
    if "data" not in state and state.get("_array") is not None:
        return state["_array"]
    if state.get("_numpy") is not None:
        return state["_numpy"]
    return tensor.data


def raw_sparse_crow(tensor: AnyTensorData) -> np.ndarray | list[int] | None:
    """Read CSR crow indices without forcing a Python-list roundtrip."""
    state = getattr(tensor, "__dict__", {})
    if (
        "sparse_crow_indices" not in state
        and state.get("_sparse_crow_array") is not None
    ):
        return state["_sparse_crow_array"]
    return tensor.sparse_crow_indices


def raw_sparse_col(tensor: AnyTensorData) -> np.ndarray | list[int] | None:
    """Read CSR column indices without forcing a Python-list roundtrip."""
    state = getattr(tensor, "__dict__", {})
    if "sparse_col_indices" not in state and state.get("_sparse_col_array") is not None:
        return state["_sparse_col_array"]
    return tensor.sparse_col_indices


def densify_tensor_values(tensor: AnyTensorData) -> np.ndarray:
    """Return dense row-major values; the Tinker SDK sends mostly-zero 2D tensors as CSR."""
    crow_raw = raw_sparse_crow(tensor)
    col_raw = raw_sparse_col(tensor)
    if crow_raw is None:
        if col_raw is not None:
            raise ValueError(
                "CSR TensorData requires sparse_crow_indices whenever sparse_col_indices is set"
            )
        return np.asarray(tensor.to_numpy()).reshape(-1)
    values = np.asarray(raw_tensor_values(tensor)).reshape(-1)
    shape = list(tensor.shape or [])
    if len(shape) == 1:
        rows, width = 1, shape[0]
    elif len(shape) == 2:
        rows, width = shape[0], shape[1]
    else:
        raise ValueError(
            "CSR TensorData must have shape [sequence] or [sequence, choices] "
            "with row pointers covering its values"
        )
    if rows < 1 or width < 1:
        raise ValueError("CSR TensorData shape dimensions must be positive")
    crow = np.asarray(crow_raw, dtype=np.int64)
    if (
        col_raw is None
        or crow.ndim != 1
        or len(crow) != rows + 1
        or crow[0] != 0
        or crow[-1] != len(values)
        or bool((np.diff(crow) < 0).any())
    ):
        raise ValueError(
            "CSR TensorData must have shape [sequence] or [sequence, choices] "
            "with row pointers covering its values"
        )
    columns = np.asarray(col_raw, dtype=np.int64)
    if columns.ndim != 1 or len(columns) != len(values):
        raise ValueError(
            "CSR TensorData must have shape [sequence] or [sequence, choices] "
            "with row pointers covering its values"
        )
    if bool(((columns < 0) | (columns >= width)).any()):
        raise ValueError("CSR TensorData column indices must be within the row width")
    row_ids = np.repeat(np.arange(rows, dtype=np.int64), np.diff(crow))
    flat_idx = row_ids * width + columns
    if flat_idx.size <= 1 or bool((np.diff(flat_idx) > 0).all()):
        dense = np.zeros(rows * width, dtype=values.dtype)
        dense[flat_idx] = values
    else:
        # Widen compact int16/int32 wire arrays so duplicate-column accumulation cannot wrap.
        acc_dtype = np.int64 if values.dtype.kind in "iu" else values.dtype
        dense = np.zeros(rows * width, dtype=acc_dtype)
        np.add.at(dense, flat_idx, values)
    return dense
