"""Tinker loss configuration and per-target policy objectives."""

from __future__ import annotations

import math

import torch

from .score_centering import REPLAY_LOSSES, validate_loss_config

RL_LOSSES = frozenset(
    {
        "importance_sampling",
        "ppo",
        "cispo",
        "dro",
        "dppo",
        "mis",
        "score_centered",
        "score_centered_tis",
        "score_centered_mis",
    }
)


def loss_config(loss_name: str, config: dict[str, float]) -> dict[str, float]:
    if loss_name in REPLAY_LOSSES:
        values = {key: float(value) for key, value in config.items()}
        validate_loss_config(loss_name, values)
        return values
    allowed = {
        "cross_entropy": frozenset(),
        "importance_sampling": frozenset(),
        "ppo": frozenset({"clip_low_threshold", "clip_high_threshold"}),
        "cispo": frozenset({"clip_low_threshold", "clip_high_threshold"}),
        "dro": frozenset({"beta"}),
        "dppo": frozenset({"tv_threshold"}),
    }
    if loss_name not in allowed:
        raise ValueError(f"unsupported loss_fn: {loss_name}")
    unexpected = set(config) - allowed[loss_name]
    if unexpected:
        raise ValueError(
            f"unsupported {loss_name} loss_fn_config: {sorted(unexpected)}"
        )
    values = {key: float(value) for key, value in config.items()}
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("loss_fn_config values must be finite")
    if loss_name in {"ppo", "cispo"}:
        low = values.get(
            "clip_low_threshold",
            0.8 if loss_name == "ppo" else 0.0,
        )
        high = values.get(
            "clip_high_threshold",
            1.2 if loss_name == "ppo" else 4.0,
        )
        if low < 0 or high < low:
            raise ValueError("clip thresholds must satisfy 0 <= low <= high")
    if loss_name == "dro" and values.get("beta", 0.05) < 0:
        raise ValueError("beta must be non-negative")
    if loss_name == "dppo" and values.get("tv_threshold", 0.1) < 0:
        raise ValueError("tv_threshold must be non-negative")
    return values


def policy_terms(
    logprobs: torch.Tensor,
    sampling_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_name: str,
    config: dict[str, float],
) -> torch.Tensor:
    log_ratio = logprobs - sampling_logprobs
    if loss_name == "importance_sampling":
        objective = log_ratio.exp() * advantages
    elif loss_name == "dppo":
        threshold = config.get("tv_threshold", 0.1)
        divergence = (logprobs.detach().exp() - sampling_logprobs.exp()).abs()
        leaving = ((advantages > 0) & (log_ratio > 0)) | (
            (advantages < 0) & (log_ratio < 0)
        )
        blocked = (leaving & (divergence > threshold)) | (advantages == 0)
        objective = log_ratio.masked_fill(blocked, -math.inf).exp() * advantages
    elif loss_name == "ppo":
        low = config.get("clip_low_threshold", 0.8)
        high = config.get("clip_high_threshold", 1.2)
        # Mask before exp so a clipped ratio cannot produce 0 * inf in backward.
        positive = advantages >= 0
        capped = positive & (log_ratio > (math.log(high) if high else -math.inf))
        ratio = log_ratio.masked_fill(capped, 0).exp()
        objective = (
            torch.where(positive, ratio.masked_fill(capped, high), ratio.clamp_min(low))
            * advantages
        )
    elif loss_name == "cispo":
        low = config.get("clip_low_threshold", 0.0)
        high = config.get("clip_high_threshold", 4.0)
        objective = log_ratio.detach().exp().clamp(low, high) * logprobs * advantages
    elif loss_name == "dro":
        beta = config.get("beta", 0.05)
        objective = logprobs * advantages - 0.5 * beta * log_ratio.square()
    else:
        raise ValueError(f"unsupported policy loss: {loss_name}")
    return objective
