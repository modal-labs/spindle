"""Native Tinker losses for Miles' packed, multi-LoRA Megatron execution.

Miles owns sequence packing, adapter routing and gradient reduction. Its response
iterator supplies the original token positions even when CP splits a sequence.
Only support logits are gathered across TP; CP gathers detached output values
and leaves each rank's local gradient unchanged.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from argparse import Namespace
from collections.abc import Mapping
from functools import partial
from inspect import signature
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from spindle.backends.score_centering import (
    REPLAY_LOSSES,
    is_head_tail,
    mis_weights,
    policy_objective,
    replay_logprobs,
)


if TYPE_CHECKING:
    from miles.utils.ft_utils.process_group_utils import GroupInfo

_HEAD_TAIL_DEFAULT_CHUNK_TOKENS = 2048
_MILES_SCORE_CENTERING_MODULE = "miles.backends.training_utils.loss.hub.score_centering"


def _has_miles_score_centering() -> bool:
    if _MILES_SCORE_CENTERING_MODULE in sys.modules:
        return True
    try:
        return importlib.util.find_spec(_MILES_SCORE_CENTERING_MODULE) is not None
    except ModuleNotFoundError:
        return False


def validate_score_centering_runtime(
    loss_fn: str,
    loss_fn_config: Mapping[str, float],
    *,
    vocab_size: int | None,
) -> None:
    """Fail fast on the driver before dispatching unsupported replay calls to GPU workers."""
    if loss_fn not in REPLAY_LOSSES:
        return
    if vocab_size is None:
        raise ValueError("replay losses require a resolved model vocabulary size")
    if is_head_tail(loss_fn_config) and not _has_miles_score_centering():
        raise ValueError(
            "head_tail score centering requires a Miles build with "
            f"{_MILES_SCORE_CENTERING_MODULE}"
        )


def _head_tail_loss_chunk(
    args: Namespace,
    chunk: torch.Tensor,
    *,
    positions: torch.Tensor,
    labels: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    ids: torch.Tensor,
    offsets: torch.Tensor,
    mask_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    weights: torch.Tensor,
    loss_fn: str,
    loss_config: dict[str, float],
    tp: Any,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Delegate head+tail score centering (arXiv:2609.20807 Eq. 14) to upstream Miles."""
    try:
        # GPU-only Miles package; absent in CPU tests.
        from miles.backends.training_utils.loss.hub.score_centering import (
            ScoreCenteringInputs,
            score_centering_loss,
            selected_log_probs_and_entropy,
        )
    except ImportError as exc:
        raise RuntimeError(
            "head_tail score centering requires a Miles build with "
            "miles.backends.training_utils.loss.hub.score_centering"
        ) from exc

    chunk = chunk.reshape(-1, chunk.shape[-1])
    starts = offsets[positions]
    lengths = offsets[positions + 1] - starts
    num_tokens = len(positions)
    rows = torch.repeat_interleave(
        torch.arange(num_tokens, device=chunk.device), lengths
    )
    local_offsets = lengths.cumsum(0) - lengths
    flat = torch.arange(rows.numel(), device=chunk.device)
    source = starts[rows] + flat - local_offsets[rows]
    k_max = int(lengths.max().item()) if lengths.numel() else 0
    width = max(k_max, 1)
    head_ids = ids.new_full((num_tokens, width), -1)
    head_logq = chunk.new_zeros((num_tokens, width), dtype=torch.float32)
    if rows.numel():
        cols = flat - local_offsets[rows]
        head_ids[rows, cols] = ids[source]
        head_logq[rows, cols] = mask_logprobs[source]

    flat_labels = labels.reshape(-1)
    valid_target = (lengths > 0) & (flat_labels >= 0)
    if args.vocab_size is not None:
        valid_target = valid_target & (flat_labels < args.vocab_size)
    target_ids = torch.where(valid_target, flat_labels, -1)
    all_ids = torch.cat((target_ids.unsqueeze(-1), head_ids), dim=-1)
    raw_chunk = getattr(args, "log_probs_chunk_size", -1)
    chunk_size = raw_chunk if raw_chunk > 0 else _HEAD_TAIL_DEFAULT_CHUNK_TOKENS
    selected, entropy = selected_log_probs_and_entropy(
        chunk,
        all_ids,
        group=tp.group if tp.size > 1 else None,
        vocab_size=args.vocab_size,
        temperature=loss_config.get("sampling_temperature", 1.0),
        chunk_size=chunk_size,
        with_entropy=True,
    )
    # Cast to float32 so empty BF16 CP ranks match non-empty ranks in CP collectives.
    sampled = selected[:, 0].float()
    train_head = selected[:, 1:].float()
    entropy = entropy.float()
    rollout_f32 = rollout_logprobs.float()
    mode = (
        "none"
        if loss_fn == "score_centered"
        else ("tis" if loss_fn == "score_centered_tis" else "mis")
    )
    head_mask = (head_ids >= 0) & weights.ne(0).unsqueeze(-1)
    token_losses, metrics = score_centering_loss(
        ScoreCenteringInputs(
            train_log_probs=sampled,
            train_head_log_probs=train_head,
            rollout_log_probs=rollout_f32,
            rollout_head_log_probs=head_logq,
            head_mask=head_mask,
            advantages=(advantages * weights).float(),
            mode=mode,
            tis_clip=loss_config.get("tis_clip", 2.0),
            mis_low=loss_config.get("mis_low", 0.2),
            mis_high=loss_config.get("mis_high", 5.0),
        )
    )
    token_losses = token_losses.float()
    with torch.no_grad():
        q_head = torch.where(head_mask, head_logq.exp(), 0.0)
        head_kl = torch.where(
            head_mask & (q_head > 0), q_head * (head_logq - train_head.detach()), 0.0
        ).sum(-1)
        q_tail = (1.0 - metrics.rollout_head_mass.float()).clamp_min(0.0)
        tail_kl = torch.where(
            q_tail > 1e-6,
            q_tail * metrics.tail_ratio.float().clamp_min(1e-12).log(),
            0.0,
        )
        active_tokens = weights.ne(0) & (lengths > 0)
        sampler_trainer_kl = torch.where(active_tokens, head_kl + tail_kl, 0.0)
    diagnostics = {
        "entropy": torch.where(lengths > 0, entropy.detach(), 0.0),
        "sampler_trainer_kl": sampler_trainer_kl,
        "sc_train_head_mass": metrics.train_head_mass.float(),
        "sc_rollout_head_mass": metrics.rollout_head_mass.float(),
        "sc_tail_ratio": metrics.tail_ratio.float(),
    }
    if loss_fn == "score_centered_tis":
        tis_clip = loss_config.get("tis_clip", 2.0)
        diagnostics["tis_clipped_fraction"] = (
            (sampled.detach() - rollout_f32) > math.log(tis_clip)
        ).float()
    elif loss_fn == "score_centered_mis":
        diagnostics["mis_masked_fraction"] = (metrics.importance_weight == 0).float()
    else:
        diagnostics["mis_masked_fraction"] = (
            mis_weights(
                sampled.detach() - rollout_f32,
                loss_config.get("mis_low", 0.2),
                loss_config.get("mis_high", 5.0),
            )
            == 0
        ).float()
    return sampled, token_losses, diagnostics


def _full_response(values, positions, length, cp):
    full = values.new_zeros(length).index_add(0, positions, values)
    if cp.size > 1:
        summed = full.detach().clone()
        dist.all_reduce(summed, group=cp.group)
        full = full + (summed - full.detach())
    return full


def _zigzag_response_spans(
    total_length: int,
    response_length: int,
    *,
    cp_rank: int,
    cp_size: int,
    qkv_format: str = "thd",
    max_seq_len: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Contiguous response spans extracted by Miles's slice_log_prob_with_cp."""
    prompt_length = total_length - response_length
    base = max_seq_len if qkv_format == "bshd" else total_length
    if base is None:
        raise ValueError("max_seq_lens is required for qkv_format='bshd'")
    chunk_size = (base + 2 * cp_size - 1) // (2 * cp_size)
    chunks = (
        (cp_rank * chunk_size, (cp_rank + 1) * chunk_size),
        (
            (2 * cp_size - cp_rank - 1) * chunk_size,
            (2 * cp_size - cp_rank) * chunk_size,
        ),
    )
    spans = []
    for chunk_start, chunk_end in chunks:
        lo = max(chunk_start, prompt_length - 1)
        hi = min(chunk_end, total_length - 1)
        if lo < hi:
            spans.append((lo - (prompt_length - 1), hi - (prompt_length - 1)))
    return tuple(spans)


def _full_rollout_logprobs(
    args: Namespace,
    batch: dict[str, Any],
    *,
    cp: GroupInfo,
    device: torch.device,
) -> list[torch.Tensor]:
    """Reassemble full rollout_log_probs from Miles's zigzag CP shards."""
    raw_response_lengths = batch.get("response_lengths")
    raw_total_lengths = batch.get("total_lengths")
    raw_rollout_log_probs = batch.get("rollout_log_probs")
    max_seq_lens = batch.get("max_seq_lens")
    qkv_format = getattr(args, "qkv_format", "thd")

    response_lengths = (
        [int(length) for length in raw_response_lengths]
        if raw_response_lengths is not None
        else []
    )
    total_lengths = (
        [int(length) for length in raw_total_lengths]
        if raw_total_lengths is not None
        else []
    )
    n = len(response_lengths)
    local_valid = (
        raw_response_lengths is not None
        and raw_total_lengths is not None
        and raw_rollout_log_probs is not None
        and len(total_lengths) == n
        and len(raw_rollout_log_probs) == n
        and (
            (max_seq_lens is None and (qkv_format != "bshd" or n == 0))
            or (max_seq_lens is not None and len(max_seq_lens) == n)
        )
        and all(
            0 <= response_length <= total_length
            for total_length, response_length in zip(
                total_lengths, response_lengths, strict=True
            )
        )
    )
    # Agree on row counts and metadata validity before any variable-size collective.
    header = torch.tensor([n, -n, int(local_valid)], dtype=torch.int64, device=device)
    dist.all_reduce(header, op=dist.ReduceOp.MIN, group=cp.group)
    min_n, neg_max_n, all_valid = header.tolist()
    max_n = -neg_max_n
    if not all_valid or min_n != max_n:
        raise ValueError(
            "all CP ranks must provide matching rollout_log_probs metadata "
            f"(local rows={n}, cp row range=[{min_n}, {max_n}], "
            f"local_valid={local_valid})"
        )
    if n == 0:
        return []

    cp_rank = getattr(cp, "rank", None)
    if cp_rank is None:
        cp_rank = dist.get_rank(cp.group)
    raw = [
        torch.as_tensor(values, dtype=torch.float32, device=device).reshape(-1)
        for values in raw_rollout_log_probs
    ]
    spans_by_sample = [
        _zigzag_response_spans(
            total_length,
            response_length,
            cp_rank=cp_rank,
            cp_size=cp.size,
            qkv_format=qkv_format,
            max_seq_len=int(max_seq_lens[i]) if max_seq_lens is not None else None,
        )
        for i, (total_length, response_length) in enumerate(
            zip(total_lengths, response_lengths, strict=True)
        )
    ]
    # A short response can look full on one rank even when all ranks received shards.
    layouts = torch.tensor(
        [
            (
                int(values.numel() == length),
                int(values.numel() == sum(b - a for a, b in spans)),
                length,
                -length,
            )
            for values, length, spans in zip(
                raw, response_lengths, spans_by_sample, strict=True
            )
        ],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(layouts, op=dist.ReduceOp.MIN, group=cp.group)
    shard_indices = []
    for i, (full, zigzag, min_len, neg_max_len) in enumerate(layouts.tolist()):
        if min_len != -neg_max_len:
            raise ValueError(
                f"response_lengths[{i}] must match across all CP ranks "
                f"(range=[{min_len}, {-neg_max_len}])"
            )
        if not full:
            if not zigzag:
                raise ValueError(
                    f"rollout_log_probs[{i}] must be full on all CP ranks or match "
                    "each rank's zigzag shard"
                )
            shard_indices.append(i)
    if not shard_indices:
        return raw

    lengths = [response_lengths[i] for i in shard_indices]
    packed = raw[0].new_zeros(sum(lengths))
    buffers = packed.split(lengths)
    for i, buffer in zip(shard_indices, buffers, strict=True):
        offset = 0
        for start, stop in spans_by_sample[i]:
            width = stop - start
            buffer[start:stop] = raw[i][offset : offset + width]
            offset += width

    dist.all_reduce(packed, group=cp.group)
    for i, buffer in zip(shard_indices, buffers, strict=True):
        raw[i] = buffer
    return raw


def loss_function(args, batch, logits, sum_of_sample_mean, *, processors):
    parallel = processors.get_parallel_state()
    # Support arithmetic owns temperature scaling. Avoid applying Miles' optional
    # true-on-policy rounding/scaling before that arithmetic.
    chunk_args = Namespace(**vars(args))
    chunk_args.true_on_policy_mode = False
    chunks = processors._iter_response_chunks(
        logits,
        args=chunk_args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=batch.get("max_seq_lens"),
        include_response_indices=True,
    )
    # Miles slices rollout_log_probs in zigzag CP order even under allgather_cp.
    full_rollout_logprobs = (
        _full_rollout_logprobs(args, batch, cp=parallel.cp, device=logits.device)
        if parallel.cp.size > 1 and getattr(args, "allgather_cp", False)
        else None
    )
    losses, records = [], []
    for i, (chunk, _, response_indices) in enumerate(chunks):
        positions = torch.as_tensor(
            response_indices, dtype=torch.long, device=logits.device
        )

        def response(key, index=i, indices=positions):
            return torch.as_tensor(batch[key][index], device=logits.device)[indices]

        ids = torch.as_tensor(
            batch["rollout_sampling_mask_ids"][i],
            dtype=torch.long,
            device=logits.device,
        )
        if args.vocab_size is None or torch.any(ids >= args.vocab_size):
            raise ValueError("sampling support exceeds the true model vocabulary")
        if full_rollout_logprobs is not None:
            rollout_logprobs = full_rollout_logprobs[i][positions]
        else:
            rollout_logprobs = torch.as_tensor(
                batch["rollout_log_probs"][i], device=logits.device
            )
            if rollout_logprobs.numel() != positions.numel():
                rollout_logprobs = rollout_logprobs[positions]
        weights = response("loss_weights") * response("loss_masks")
        if is_head_tail(batch["loss_fn_config"]):
            sampled, token_losses, diagnostics = _head_tail_loss_chunk(
                args,
                chunk,
                positions=positions,
                labels=response("target_tokens"),
                rollout_logprobs=rollout_logprobs,
                ids=ids,
                offsets=torch.as_tensor(
                    batch["rollout_sampling_mask_offsets"][i],
                    dtype=torch.long,
                    device=logits.device,
                ),
                mask_logprobs=torch.as_tensor(
                    batch["rollout_sampling_mask_logprobs"][i],
                    dtype=torch.float32,
                    device=logits.device,
                ),
                advantages=response("advantages"),
                weights=weights,
                loss_fn=batch["loss_fn"],
                loss_config=batch["loss_fn_config"],
                tp=parallel.tp,
            )
        else:
            local = {
                "token_indices": positions,
                "labels": response("target_tokens"),
                "sampling_logprobs": rollout_logprobs,
                "sampling_mask_ids": ids,
                "sampling_mask_offsets": torch.as_tensor(
                    batch["rollout_sampling_mask_offsets"][i],
                    dtype=torch.long,
                    device=logits.device,
                ),
                "loss_name": batch["loss_fn"],
                "loss_config": batch["loss_fn_config"],
            }
            if "rollout_sampling_mask_logprobs" in batch:
                local["sampling_mask_logprobs"] = torch.as_tensor(
                    batch["rollout_sampling_mask_logprobs"][i], device=logits.device
                )
            sampled, correction, diagnostics = replay_logprobs(
                chunk,
                local,
                tp_rank=parallel.tp.rank,
                tp_size=parallel.tp.size,
                tp_group=parallel.tp.group,
            )
            objective = policy_objective(
                sampled,
                correction,
                local["sampling_logprobs"],
                batch["loss_fn"],
                batch["loss_fn_config"],
            )
            token_losses = -objective * response("advantages") * weights
        length = batch["response_lengths"][i]
        full_loss = _full_response(token_losses, positions, length, parallel.cp).sum()
        logprobs = _full_response(sampled, positions, length, parallel.cp)
        # Counts describe trained tokens, independent of advantage and client
        # normalization. Zero-advantage samples still contribute diagnostics.
        active_mask = weights.ne(0)
        totals = {"tokens": active_mask.float().sum()}
        totals.update(
            {key: value[active_mask].sum() for key, value in diagnostics.items()}
        )
        keys = list(totals)
        values = torch.stack([totals[key] for key in keys]).detach()
        if parallel.cp.size > 1:
            dist.all_reduce(values, group=parallel.cp.group)
        losses.append(full_loss)
        records.append(
            {
                "sample_index": batch["sample_indices"][i],
                "loss": full_loss.detach().cpu(),
                "logprobs": logprobs.detach().cpu(),
                "metrics": dict(zip(keys, values.cpu().tolist(), strict=True)),
            }
        )
    loss = torch.stack(losses).sum() if losses else logits.sum(dtype=torch.float32) * 0
    return loss, {"loss": loss.detach(), "per_datum": records}


def install_losses(tinker_losses, logit_processors):
    registry = getattr(tinker_losses, "TINKER_LOSS_FUNCTIONS", None)
    chunks = getattr(logit_processors, "_iter_response_chunks", None)
    if (
        not isinstance(registry, dict)
        or not callable(chunks)
        or "include_response_indices" not in signature(chunks).parameters
        or not callable(getattr(logit_processors, "get_parallel_state", None))
    ):
        raise RuntimeError(
            "Miles exact-support replay requires the Tinker loss registry, "
            "parallel state, and _iter_response_chunks(include_response_indices=...)"
        )
    native_loss = partial(loss_function, processors=logit_processors)
    tinker_losses.TINKER_LOSS_FUNCTIONS.update(
        dict.fromkeys(REPLAY_LOSSES, native_loss)
    )
