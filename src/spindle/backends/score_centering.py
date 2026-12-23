"""Shared score centering on exact or partial sampler support.

The correction is E_q[w grad(log p)], including when the sampled token's
importance weight is zero. See arXiv:2609.20807, equation 11. Both w and q*w
are detached. Normalization over the recorded support also replays top-p.
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from spindle.stability.config import MAX_SAMPLING_MASK_SUPPORT_TOKENS

MAX_HEAD_TAIL_SUPPORT_TOKENS = 128

REPLAY_LOSSES = frozenset(
    {"mis", "score_centered", "score_centered_tis", "score_centered_mis"}
)


def is_head_tail(config: Mapping[str, Any]) -> bool:
    return bool(config.get("head_tail", 0.0))


def validate_loss_config(name, config):
    allowed = {"sampling_temperature"}
    if name in {"mis", "score_centered_mis"}:
        allowed |= {"mis_low", "mis_high"}
    if name == "score_centered_tis":
        allowed |= {"tis_clip"}
    if name != "mis":
        allowed |= {"head_tail"}
    if set(config) - allowed:
        raise ValueError(
            f"unsupported {name} loss_fn_config: {sorted(set(config) - allowed)}"
        )
    if any(not math.isfinite(value) for value in config.values()):
        raise ValueError("loss_fn_config values must be finite")
    if "head_tail" in config and config["head_tail"] not in (0.0, 1.0):
        raise ValueError("head_tail must be 0 or 1")
    if not 0 < config.get("mis_low", 0.2) <= config.get("mis_high", 5.0):
        raise ValueError("MIS thresholds must satisfy 0 < mis_low <= mis_high")
    if "tis_clip" in config and config["tis_clip"] <= 0:
        raise ValueError("tis_clip must be positive")
    if "sampling_temperature" not in config or config["sampling_temperature"] <= 0:
        raise ValueError("sampling_temperature must be explicitly set and positive")


def has_duplicate_tokens(values):
    ordered = np.sort(values)
    return bool(np.any(ordered[1:] == ordered[:-1]))


def validate_support(inputs, labels, weights, *, centered, head_tail=False):
    if head_tail and not centered:
        raise ValueError("head_tail score centering requires sampling_mask_logprobs")
    required = {"sampling_mask_ids", "sampling_mask_offsets"}
    if centered:
        required.add("sampling_mask_logprobs")
    if not required <= inputs.keys():
        raise ValueError(f"loss requires replay tensors: {sorted(required)}")
    arrays = {}
    for name in required | ({"sampling_mask_logprobs"} & inputs.keys()):
        tensor = inputs[name]
        expected_dtype = "float32" if name == "sampling_mask_logprobs" else "int64"
        if tensor.dtype != expected_dtype or tensor.sparse_crow_indices is not None:
            raise ValueError(
                f"{name} must be a dense one-dimensional {expected_dtype} tensor"
            )
        values = np.asarray(tensor.to_numpy()).reshape(-1)
        if list(tensor.shape or ()) != [values.size]:
            raise ValueError(
                f"{name} must be a dense one-dimensional {expected_dtype} tensor"
            )
        arrays[name] = values
    ids, offsets = arrays["sampling_mask_ids"], arrays["sampling_mask_offsets"]
    if (
        len(offsets) != len(labels) + 1
        or offsets[0] != 0
        or offsets[-1] != len(ids)
        or np.any(ids < 0)
        or np.any(offsets < 0)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("invalid sampling support IDs or offsets")
    logq = arrays.get("sampling_mask_logprobs")
    if logq is not None and (
        len(logq) != len(ids) or not np.isfinite(logq).all() or np.any(logq > 0)
    ):
        raise ValueError("sampling_mask_logprobs must align with support IDs")
    trained = np.asarray(weights) != 0
    lengths = np.diff(offsets)
    max_width = (
        MAX_HEAD_TAIL_SUPPORT_TOKENS if head_tail else MAX_SAMPLING_MASK_SUPPORT_TOKENS
    )
    if lengths.size and int(lengths.max()) > max_width:
        raise ValueError(
            f"sampling support width {int(lengths.max())} exceeds limit {max_width}"
        )
    if np.any(trained & (lengths == 0)):
        raise ValueError("every trained target must have a recorded support")
    sampled = np.asarray(inputs["logprobs"].to_numpy()).reshape(-1)
    for i in np.flatnonzero(lengths):
        start, end = offsets[i], offsets[i + 1]
        support = ids[start:end]
        if support.size == 1:
            duplicate = False
            selected = 0 if support[0] == labels[i] else None
        elif support.size <= 8:
            small = support.tolist()
            duplicate = len(set(small)) != len(small)
            selected = small.index(labels[i]) if labels[i] in small else None
        else:
            duplicate = has_duplicate_tokens(support)
            matches = np.flatnonzero(support == labels[i])
            selected = matches[0] if matches.size else None
        if duplicate:
            raise ValueError("sampling support contains duplicate tokens")
        if trained[i] and selected is None and not head_tail:
            raise ValueError("every trained target must have a recorded support")
        if logq is not None:
            values = logq[start:end]
            if support.size == 1:
                mass = math.exp(float(values[0]))
            elif support.size <= 8:
                mass = sum(map(math.exp, values.tolist()))
            else:
                mass = float(np.exp(values.astype(np.float64)).sum())
            if head_tail:
                if mass <= 0.0 or mass > 1.0 + 1e-4:
                    raise ValueError(
                        "partial sampling head probabilities must sum to (0, 1]"
                    )
                if trained[i]:
                    if int(labels[i]) < 0:
                        raise ValueError("trained target token ID must be non-negative")
                    sampled_lp = float(sampled[i])
                    if not math.isfinite(sampled_lp) or sampled_lp > 0.0:
                        raise ValueError("invalid sampled logprob")
                    if selected is not None:
                        if not math.isclose(
                            logq[start + selected], sampled_lp, abs_tol=1e-4
                        ):
                            raise ValueError(
                                "sampled logprob disagrees with support probability"
                            )
                    elif math.exp(sampled_lp) > max(0.0, 1.0 - mass) + 1e-4:
                        raise ValueError(
                            "sampled tail probability exceeds remaining tail mass"
                        )
            else:
                if not math.isclose(mass, 1, abs_tol=1e-4):
                    raise ValueError("sampling support probabilities must sum to one")
                if trained[i] and not math.isclose(
                    logq[start + selected], sampled[i], abs_tol=1e-4
                ):
                    raise ValueError(
                        "sampled logprob disagrees with support probability"
                    )
    return {
        "sampling_mask_ids": torch.tensor(ids, dtype=torch.long),
        "sampling_mask_offsets": torch.tensor(offsets, dtype=torch.long),
        "sampling_mask_logprobs": torch.tensor(
            logq if logq is not None else [], dtype=torch.float32
        ),
    }


def mis_weights(log_ratio, low, high):
    # Mask before exponentiation: an excluded extreme ratio must not yield inf*0.
    keep = (log_ratio >= math.log(low)) & (log_ratio <= math.log(high))
    return log_ratio.masked_fill(~keep, 0).exp().masked_fill(~keep, 0).detach()


def tis_weights(log_ratio, clip):
    return log_ratio.clamp(max=math.log(clip)).exp().detach()


def policy_objective(logprobs, correction, sampling_logprobs, name, config):
    if name == "score_centered":
        ratio = torch.ones_like(logprobs)
    elif name == "score_centered_tis":
        ratio = tis_weights(
            logprobs.detach() - sampling_logprobs,
            config.get("tis_clip", 2.0),
        )
    else:
        ratio = mis_weights(
            logprobs.detach() - sampling_logprobs,
            config.get("mis_low", 0.2),
            config.get("mis_high", 5.0),
        )
    return ratio * torch.where(ratio != 0, logprobs, 0.0) - correction


class _SumVocabShards(torch.autograd.Function):
    """Collect disjoint logits; each TP rank evaluates the same scalar loss."""

    @staticmethod
    def forward(ctx, values, group):
        result = values.clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx, grad):  # ty: ignore[incompatible-method-override]
        return grad, None


def support_indices(
    offsets: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    starts = offsets[positions]
    lengths = offsets[positions + 1] - starts
    rows = torch.repeat_interleave(
        torch.arange(len(positions), device=positions.device), lengths
    )
    local_offsets = lengths.cumsum(0) - lengths
    cols = torch.arange(rows.numel(), device=positions.device) - local_offsets[rows]
    return rows, cols, starts[rows] + cols, lengths


def replay_diagnostics(
    log_ratio: torch.Tensor,
    name: str,
    config: Mapping[str, float],
    weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if name == "score_centered_tis":
        return {
            "tis_clipped_fraction": (
                log_ratio > math.log(config.get("tis_clip", 2.0))
            ).float()
        }
    if weight is None or name != "score_centered_mis":
        weight = mis_weights(
            log_ratio, config.get("mis_low", 0.2), config.get("mis_high", 5.0)
        )
    diagnostics = {"mis_masked_fraction": (weight == 0).float()}
    if name == "score_centered_mis":
        diagnostics.update(
            log_ratio_sq=log_ratio.square(),
            mis_masked_high_fraction=(
                log_ratio > math.log(config.get("mis_high", 5.0))
            ).float(),
            log_ratio_gt_3=(log_ratio.abs() > 3.0).float(),
        )
    return diagnostics


def replay_logprobs(logits, batch, *, tp_rank=0, tp_size=1, tp_group=None):
    """Return target logprobs and E_q[w log p] with detached q*w.

    Only support logits are materialized in FP32. Positions refer to the packed
    batch before CP partitioning, so arbitrary CP order preserves alignment.
    Empty, untrained prompt/padding rows return zero.
    """
    logits = logits.reshape(-1, logits.shape[-1])
    positions = batch["token_indices"].to(logits.device)
    offsets = batch["sampling_mask_offsets"].to(logits.device)
    rows, _, source, _ = support_indices(offsets, positions)
    ids = batch["sampling_mask_ids"].to(logits.device)[source]
    vocab_start = tp_rank * logits.shape[-1]
    local_ids = ids - vocab_start
    owned = (local_ids >= 0) & (local_ids < logits.shape[-1])
    if torch.any(ids >= tp_size * logits.shape[-1]):
        raise ValueError("sampling support token exceeds model vocabulary")
    values = logits[rows, local_ids.clamp(0, logits.shape[-1] - 1)].float()
    values = values.masked_fill(~owned, 0)
    if tp_size > 1:
        values = _SumVocabShards.apply(values, tp_group)
    values = values / batch["loss_config"].get("sampling_temperature", 1.0)
    maxima = values.new_full((len(positions),), -torch.inf)
    maxima.scatter_reduce_(0, rows, values.detach(), reduce="amax")
    totals = values.new_zeros(len(positions)).index_add(
        0, rows, (values - maxima[rows]).exp()
    )
    logp = values - maxima[rows] - totals[rows].log()
    chosen = ids == batch["labels"].reshape(-1)[rows]
    sampled = values.new_zeros(len(positions)).index_add(0, rows[chosen], logp[chosen])
    correction = values.new_zeros(len(positions))
    p_detached = logp.detach().exp()
    diagnostics = {
        "entropy": correction.index_add(
            0,
            rows,
            torch.where(p_detached > 0, -(p_detached * logp.detach()), 0.0),
        ),
    }
    if batch["loss_name"] in {
        "score_centered",
        "score_centered_tis",
        "score_centered_mis",
    }:
        logq = batch["sampling_mask_logprobs"].to(logits.device)[source]
        q = logq.exp()
        p = p_detached
        delta = logp.detach() - logq
        # Adding p - q sums to zero and avoids cancellation when the policies nearly agree.
        kl = torch.where(
            delta > 1,
            (p - q) - q * delta,
            q * (torch.expm1(delta) - delta),
        )
        diagnostics["sampler_trainer_kl"] = correction.index_add(
            0, rows, torch.where(q > 0, kl, p)
        )
        if batch["loss_name"] == "score_centered_tis":
            clip = batch["loss_config"].get("tis_clip", 2.0)
            coefficients = torch.minimum(p, clip * q)
        elif batch["loss_name"] == "score_centered_mis":
            weights = mis_weights(
                delta,
                batch["loss_config"].get("mis_low", 0.2),
                batch["loss_config"].get("mis_high", 5.0),
            )
            coefficients = q * weights
            diagnostics["mis_masked_trainer_mass"] = correction.index_add(
                0, rows, p.masked_fill(weights != 0, 0.0)
            )
        else:
            coefficients = q
        coeff = coefficients.detach()
        correction = correction.index_add(
            0, rows, coeff * torch.where(coeff != 0, logp, 0.0)
        )
    log_ratio = sampled.detach() - batch["sampling_logprobs"].reshape(-1)
    diagnostics.update(
        replay_diagnostics(log_ratio, batch["loss_name"], batch["loss_config"])
    )
    return sampled, correction, diagnostics
