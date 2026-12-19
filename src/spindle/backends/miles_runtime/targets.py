"""Score alternative labels using the same model forward pass.

Miles keeps its CP sequence slicing and TP vocabulary layout. Candidate columns are
padded to a common width to share one vocabulary softmax, then trimmed per datum.
Unsupported scoring modes keep the per-column single-target path.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from spindle.backends.candidate_logprobs import (
    CandidateLogProbs,
    PackedCandidateCrossEntropy,
)

_DEFAULT_PACKED_CHUNK_ROWS = 2048


def _context_parallel_size(args: Any) -> int:
    # Miles v0.2.0 keeps parallel sizes under args.backend.
    size = getattr(args, "context_parallel_size", None)
    if size is not None:
        return int(size)
    backend = getattr(args, "backend", None)
    return int(getattr(backend, "context_parallel_size", 1))


def _resolve_parallel_state(tinker_losses: Any) -> tuple[bool, Any | None]:
    """Return ``(ok, parallel_state)``; ``ok=False`` refuses packed TP execution."""
    getter = getattr(tinker_losses, "get_parallel_state", None)
    if getter is None:
        try:
            # Miles v0.1.1 does not re-export get_parallel_state on tinker_losses.
            from miles.backends.training_utils.parallel import (
                get_parallel_state as getter,
            )
        except ImportError:
            getter = None
    if getter is not None:
        try:
            return True, getter()
        except AssertionError:
            pass
    if dist.is_initialized() and dist.get_world_size() > 1:
        return False, None
    return True, None


def _is_multi_target_batch(target_tokens: Any) -> bool:
    for values in target_tokens:
        if isinstance(values, torch.Tensor):
            if values.ndim == 2:
                return True
        elif np.asarray(values).ndim == 2:
            return True
    return False


def _to_numpy(values: Any, dtype: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(values, dtype=dtype)


def _pack_loss_masks(
    loss_masks: list[Any],
    response_lengths: list[int],
    total_rows: int,
    device: torch.device,
) -> torch.Tensor:
    """Assemble [total_rows] float32 response masks on ``device`` without CUDA->CPU stalls."""
    if total_rows == 0:
        return torch.empty((0,), device=device, dtype=torch.float32)
    if all(
        isinstance(m, torch.Tensor) and m.device == device
        for m, r in zip(loss_masks, response_lengths, strict=True)
        if r > 0
    ):
        parts = [
            m[-r:].to(dtype=torch.float32)
            for m, r in zip(loss_masks, response_lengths, strict=True)
            if r > 0
        ]
        return torch.cat(parts)
    packed_np = np.empty(total_rows, dtype=np.float32)
    offset = 0
    for m, r in zip(loss_masks, response_lengths, strict=True):
        if r > 0:
            packed_np[offset : offset + r] = _to_numpy(m, np.float32)[-r:]
            offset += r
    masks_t = torch.from_numpy(packed_np)
    pin = device.type == "cuda"
    if pin:
        masks_t = masks_t.pin_memory()
    return masks_t.to(device, non_blocking=pin)


def _gather_outputs_single_sync(
    tinker_losses: Any,
    args: Any,
    batch: dict[str, Any],
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
) -> list[dict[str, Any]]:
    """Reassemble 1-D/2-D per-datum logprobs across CP in one collective and one .cpu()."""
    if not per_datum_losses:
        return []
    parallel_state = tinker_losses.get_parallel_state()
    cp_size = parallel_state.cp.size
    detached = [lp.detach().float() for lp in log_probs]
    device = detached[0].device
    if cp_size > 1:
        response_lengths = batch["response_lengths"]
        local_positions = tinker_losses._local_response_values(
            args,
            batch,
            [torch.arange(n, device=device) for n in response_lengths],
        )
        full_gpu = []
        for lp, positions, n in zip(
            detached, local_positions, response_lengths, strict=True
        ):
            shape = (n, *lp.shape[1:])
            buf = lp.new_zeros(shape)
            if positions.numel():
                buf.index_copy_(0, positions, lp)
            full_gpu.append(buf)
    else:
        full_gpu = detached

    shapes = [tuple(lp.shape) for lp in full_gpu]
    numels = [lp.numel() for lp in full_gpu]
    losses_stack = torch.stack(
        [
            loss.detach().to(device=device, dtype=torch.float32).reshape(())
            if isinstance(loss, torch.Tensor)
            else full_gpu[0].new_tensor(loss, dtype=torch.float32)
            for loss in per_datum_losses
        ]
    )
    packed = torch.cat([losses_stack, *(lp.reshape(-1) for lp in full_gpu)])
    if cp_size > 1:
        dist.all_reduce(packed, group=parallel_state.cp.group)
    packed_cpu = packed.cpu()
    num_datums = len(full_gpu)
    full_losses = [loss.clone() for loss in packed_cpu[:num_datums].unbind()]
    full_lps = [
        chunk.reshape(shape).clone()
        for chunk, shape in zip(
            packed_cpu[num_datums:].split(numels), shapes, strict=True
        )
    ]
    return [
        {"sample_index": sample_index, "logprobs": full_lp, "loss": full_loss}
        for sample_index, full_lp, full_loss in zip(
            batch["sample_indices"], full_lps, full_losses, strict=True
        )
    ]


def _packed_cross_entropy(
    args: Any,
    batch: dict[str, Any],
    logits: torch.Tensor,
    tp_group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, dict[str, Any]] | None:
    """Run 2-D multi-target cross entropy over all datums packed in one chunked pass.

    Returns ``None`` if layout invariants do not hold so the caller falls back to Miles.
    """
    target_arrays = [_to_numpy(v, np.int64) for v in batch["target_tokens"]]
    weight_arrays = [_to_numpy(v, np.float32) for v in batch["loss_weights"]]
    total_lengths = [int(x) for x in batch["total_lengths"]]
    response_lengths = [int(x) for x in batch["response_lengths"]]
    num_datums = len(target_arrays)

    widths = [arr.shape[1] if arr.ndim == 2 else 0 for arr in target_arrays]
    max_width = max(widths, default=0)
    if max_width == 0:
        return None
    if any(r < 0 for r in response_lengths) or any(t < 0 for t in total_lengths):
        return None
    total_rows = sum(response_lengths)
    if total_rows == 0:
        loss = logits[..., :0].sum(dtype=torch.float32)
        empty_lps = [
            torch.empty((0, w) if w else (0,), dtype=torch.float32) for w in widths
        ]
        per_datum = [
            {
                "sample_index": sample_index,
                "logprobs": lp,
                "loss": torch.tensor(0.0, dtype=torch.float32),
            }
            for sample_index, lp in zip(batch["sample_indices"], empty_lps, strict=True)
        ]
        return loss, {"loss": loss.detach(), "per_datum": per_datum}

    flat_rows = logits.size(1)
    row_indices_np = np.empty(total_rows, dtype=np.int64)
    datum_ids_np = np.empty(total_rows, dtype=np.int64)
    packed_targets_np = np.full((total_rows, max_width), -100, dtype=np.int64)
    packed_weights_np = np.zeros((total_rows, max_width), dtype=np.float32)

    slot_start = 0
    prev_end = 0
    row_offset = 0
    for i, (t_arr, w_arr, total_len, resp_len, width) in enumerate(
        zip(
            target_arrays,
            weight_arrays,
            total_lengths,
            response_lengths,
            widths,
            strict=True,
        )
    ):
        if resp_len > 0:
            end_logit = slot_start + total_len - 1
            start_logit = end_logit - resp_len
            if (
                start_logit < slot_start
                or start_logit < prev_end
                or end_logit > flat_rows
                or t_arr.shape[0] < resp_len
                or w_arr.shape != t_arr.shape
            ):
                return None
            prev_end = end_logit
            row_slice = slice(row_offset, row_offset + resp_len)
            row_indices_np[row_slice] = np.arange(
                start_logit, end_logit, dtype=np.int64
            )
            datum_ids_np[row_slice] = i
            if width:
                packed_targets_np[row_slice, :width] = t_arr[-resp_len:]
                packed_weights_np[row_slice, :width] = w_arr[-resp_len:]
            else:
                packed_targets_np[row_slice, 0] = t_arr[-resp_len:]
                packed_weights_np[row_slice, 0] = w_arr[-resp_len:]
            row_offset += resp_len
        slot_start += total_len

    device = logits.device
    pin = device.type == "cuda"
    row_indices_t = torch.from_numpy(row_indices_np)
    datum_ids_t = torch.from_numpy(datum_ids_np)
    targets_t = torch.from_numpy(packed_targets_np)
    weights_t = torch.from_numpy(packed_weights_np)
    if pin:
        row_indices_t = row_indices_t.pin_memory()
        datum_ids_t = datum_ids_t.pin_memory()
        targets_t = targets_t.pin_memory()
        weights_t = weights_t.pin_memory()
    row_indices_t = row_indices_t.to(device, non_blocking=pin)
    datum_ids_t = datum_ids_t.to(device, non_blocking=pin)
    targets_t = targets_t.to(device, non_blocking=pin)
    weights_t = weights_t.to(device, non_blocking=pin)

    masks_gpu = _pack_loss_masks(
        batch["loss_masks"], response_lengths, total_rows, device
    )
    weights_t.mul_(masks_gpu[:, None])

    raw_temp = getattr(args, "rollout_temperature", 1.0)
    temperature = float(raw_temp) if raw_temp and float(raw_temp) > 0 else 1.0
    raw_chunk = getattr(args, "log_probs_chunk_size", None)
    chunk_size = (
        int(raw_chunk)
        if raw_chunk and int(raw_chunk) > 0
        else _DEFAULT_PACKED_CHUNK_ROWS
    )

    loss, per_datum_losses_gpu, packed_lp_gpu = PackedCandidateCrossEntropy.apply(
        logits,
        row_indices_t,
        targets_t,
        weights_t,
        datum_ids_t,
        num_datums,
        tp_group,
        temperature,
        chunk_size,
    )

    # One combined D2H transfer for all datum losses and candidate logprobs.
    combined_cpu = torch.cat(
        [per_datum_losses_gpu.detach(), packed_lp_gpu.detach().reshape(-1)]
    ).cpu()
    losses_cpu = combined_cpu[:num_datums]
    lp_2d_cpu = combined_cpu[num_datums:].reshape(total_rows, max_width)
    per_datum: list[dict[str, Any]] = []
    pos = 0
    for i, (sample_index, resp_len, width) in enumerate(
        zip(batch["sample_indices"], response_lengths, widths, strict=True)
    ):
        span = lp_2d_cpu[pos : pos + resp_len]
        pos += resp_len
        datum_lp = span[:, :width].clone() if width else span[:, 0].clone()
        per_datum.append(
            {
                "sample_index": sample_index,
                "logprobs": datum_lp,
                "loss": losses_cpu[i].clone(),
            }
        )
    return loss, {"loss": loss.detach(), "per_datum": per_datum}


def install_multi_target_hooks(tinker_losses: Any, math_utils: Any = None) -> None:
    original_target = tinker_losses._target_logprobs
    if math_utils is not None:
        _install_candidate_log_probs(math_utils)

    @wraps(original_target)
    def target_logprobs(
        args: Any, batch: dict[str, Any], logits: torch.Tensor
    ) -> list[torch.Tensor]:
        targets = [torch.as_tensor(values) for values in batch["target_tokens"]]
        if all(target.ndim == 1 for target in targets):
            return original_target(args, batch, logits)
        widths = [target.shape[1] if target.ndim == 2 else 1 for target in targets]
        width = max(widths)
        if (
            math_utils is not None
            # A CP rank may own no rows of a short 1-D padding row; Miles hands back that
            # shard as 1-D and the v0.1.1 CP gather would all-reduce mismatched shapes.
            and (
                _context_parallel_size(args) == 1
                or all(target.ndim == 2 for target in targets)
            )
            and not args.allgather_cp
            and not args.true_on_policy_mode
            and "rollout_sampling_mask_ids" not in batch
        ):
            joint_batch = dict(batch)
            joint_batch["unconcat_tokens"] = [
                torch.as_tensor(tokens)[:, None].expand(-1, width)
                for tokens in batch["unconcat_tokens"]
            ]
            joint_batch["target_tokens"] = [
                torch.cat([target, target[:, -1:].expand(-1, width - count)], dim=-1)
                if target.ndim == 2
                else target[:, None].expand(-1, width)
                for target, count in zip(targets, widths, strict=True)
            ]
            scores = original_target(args, joint_batch, logits)
            # An empty CP shard comes back 1-D.
            return [
                score.reshape(-1, width)[:, :count]
                if target.ndim == 2
                else score.reshape(-1, width)[:, 0]
                for score, target, count in zip(scores, targets, widths, strict=True)
            ]
        columns = []
        for column in range(max(widths)):
            column_batch = dict(batch)
            column_batch["target_tokens"] = [
                target[:, min(column, width - 1)] if target.ndim == 2 else target
                for target, width in zip(targets, widths, strict=True)
            ]
            columns.append(original_target(args, column_batch, logits))
        return [
            torch.stack([columns[column][index] for column in range(width)], dim=-1)
            if target.ndim == 2
            else columns[0][index]
            for index, (target, width) in enumerate(zip(targets, widths, strict=True))
        ]

    tinker_losses._target_logprobs = target_logprobs
    if hasattr(tinker_losses, "_local_response_masks"):
        _install_v012_hooks(tinker_losses)
    else:
        _install_v011_hooks(tinker_losses)

    if hasattr(tinker_losses, "cross_entropy_loss_function"):
        _install_packed_cross_entropy_hook(tinker_losses)


def _install_packed_cross_entropy_hook(tinker_losses: Any) -> None:
    original_ce = tinker_losses.cross_entropy_loss_function

    @wraps(original_ce)
    def cross_entropy_loss_function(
        args: Any,
        batch: dict[str, Any],
        logits: torch.Tensor,
        sum_of_sample_mean: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if (
            _is_multi_target_batch(batch["target_tokens"])
            and _context_parallel_size(args) == 1
            and getattr(args, "qkv_format", "thd") == "thd"
            and getattr(args, "log_probs_backend", "torch") != "fused"
            and getattr(args, "loss_type", None) != "score_centering"
            and not getattr(args, "recompute_loss_function", False)
            and not getattr(args, "allgather_cp", False)
            and not getattr(args, "true_on_policy_mode", False)
            and "rollout_sampling_mask_ids" not in batch
            and "total_lengths" in batch
            and "response_lengths" in batch
            and "sample_indices" in batch
            and logits.ndim == 3
            and logits.size(0) == 1
            and logits.dtype != torch.float16
        ):
            ok, parallel_state = _resolve_parallel_state(tinker_losses)
            if ok and (parallel_state is None or parallel_state.cp.size == 1):
                tp_group = (
                    parallel_state.tp.group if parallel_state is not None else None
                )
                packed = _packed_cross_entropy(args, batch, logits, tp_group)
                if packed is not None:
                    return packed
        return original_ce(args, batch, logits, sum_of_sample_mean)

    tinker_losses.cross_entropy_loss_function = cross_entropy_loss_function
    loss_table = getattr(tinker_losses, "TINKER_LOSS_FUNCTIONS", None)
    if isinstance(loss_table, dict) and "cross_entropy" in loss_table:
        loss_table["cross_entropy"] = cross_entropy_loss_function


def _install_candidate_log_probs(math_utils: Any) -> None:
    original = math_utils.compute_log_probs

    @wraps(original)
    def compute_log_probs(
        logits: torch.Tensor,
        tokens: torch.Tensor,
        process_group: dist.ProcessGroup | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if tokens.ndim == 2:
            if kwargs.get("sampling_mask") is not None or kwargs.get(
                "true_on_policy_mode"
            ):
                raise ValueError(
                    "candidate label scoring supports neither sampling masks nor true-on-policy mode"
                )
            return CandidateLogProbs.apply(logits, tokens, process_group)
        return original(logits, tokens, process_group, **kwargs)

    math_utils.compute_log_probs = compute_log_probs


def _expand_masks(
    masks: list[torch.Tensor], log_probs: list[torch.Tensor]
) -> list[torch.Tensor]:
    return [
        mask.unsqueeze(-1) if log_prob.ndim == 2 else mask
        for mask, log_prob in zip(masks, log_probs, strict=True)
    ]


def _install_v011_hooks(tinker_losses: Any) -> None:
    original_masks = tinker_losses._response_masks

    @wraps(original_masks)
    def response_masks(
        batch: dict[str, Any], log_probs: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        return _expand_masks(original_masks(batch, log_probs), log_probs)

    tinker_losses._response_masks = response_masks


def _install_v012_hooks(tinker_losses: Any) -> None:
    original_masks = tinker_losses._local_response_masks

    @wraps(original_masks)
    def local_response_masks(
        args: Any, batch: dict[str, Any], log_probs: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        return _expand_masks(original_masks(args, batch, log_probs), log_probs)

    original_outputs = tinker_losses._gather_per_datum_outputs
    has_single_sync = hasattr(tinker_losses, "get_parallel_state") and hasattr(
        tinker_losses, "_local_response_values"
    )

    @wraps(original_outputs)
    def gather_per_datum_outputs(
        args: Any,
        batch: dict[str, Any],
        log_probs: list[torch.Tensor],
        per_datum_losses: list[torch.Tensor],
    ) -> list[dict[str, Any]]:
        widths = [
            log_prob.shape[1] if log_prob.ndim == 2 else 0 for log_prob in log_probs
        ]
        if not any(widths):
            return original_outputs(args, batch, log_probs, per_datum_losses)
        if has_single_sync and "sample_indices" in batch:
            return _gather_outputs_single_sync(
                tinker_losses, args, batch, log_probs, per_datum_losses
            )
        columns = [
            original_outputs(
                args,
                batch,
                [
                    log_prob[:, min(column, width - 1)] if width else log_prob
                    for log_prob, width in zip(log_probs, widths, strict=True)
                ],
                per_datum_losses,
            )
            for column in range(max(widths))
        ]
        return [
            {
                **output,
                "logprobs": torch.stack(
                    [columns[column][index]["logprobs"] for column in range(width)],
                    dim=-1,
                )
                if width
                else output["logprobs"],
            }
            for index, (output, width) in enumerate(
                zip(columns[0], widths, strict=True)
            )
        ]

    tinker_losses._local_response_masks = local_response_masks
    tinker_losses._gather_per_datum_outputs = gather_per_datum_outputs
