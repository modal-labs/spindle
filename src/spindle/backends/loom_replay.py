"""Score centering and sampler-support replay losses for the Loom backend."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from loom import IGNORE_INDEX, LossChunk
from loom.layers.head import selected_logprobs
from torch import Tensor

from .score_centering import (
    is_head_tail,
    mis_weights,
    policy_objective,
    replay_logprobs,
)

_ENTROPY_SUBCHUNK_ROWS = 512


@dataclass
class ReplaySupport:
    ids: Tensor
    offsets: Tensor
    logprobs: Tensor | None


@torch.no_grad()
def _full_vocab_entropy(logits: Tensor, active: Tensor) -> Tensor:
    entropy = logits.new_zeros(logits.size(0), dtype=torch.float32)
    for rows in active.nonzero().flatten().split(_ENTROPY_SUBCHUNK_ROWS):
        log_p = torch.nn.functional.log_softmax(logits.index_select(0, rows), dim=-1)
        p = log_p.exp()
        entropy[rows] = -torch.where(p > 0, p * log_p, 0.0).sum(dim=-1)
    return entropy


def compute_replay_loss_chunk(
    chunk: LossChunk,
    support: ReplaySupport,
    weights: Tensor,
    sampling: Tensor,
    advantages: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Compute exact-support or head+tail replay loss and diagnostics on one chunk."""
    positions = chunk.row_indices + 1
    sampling = sampling.masked_fill(~chunk.mask, 0.0)
    advantages = advantages.masked_fill(~chunk.mask, 0.0)
    if is_head_tail(loss_config):
        return _head_tail_replay_chunk(
            chunk,
            support,
            positions,
            sampling,
            advantages * weights,
            loss_fn,
            loss_config,
        )
    sampled, correction, diagnostics = replay_logprobs(
        chunk.logits,
        {
            "token_indices": positions,
            "labels": chunk.target_ids,
            "sampling_logprobs": sampling,
            "sampling_mask_ids": support.ids,
            "sampling_mask_offsets": support.offsets,
            "sampling_mask_logprobs": support.logprobs,
            "loss_name": loss_fn,
            "loss_config": loss_config,
        },
    )
    objective = policy_objective(sampled, correction, sampling, loss_fn, loss_config)
    token_losses = torch.where(chunk.mask, -objective * advantages * weights, 0.0)
    return sampled, token_losses, diagnostics


def _head_tail_replay_chunk(
    chunk: LossChunk,
    support: ReplaySupport,
    positions: Tensor,
    sampling: Tensor,
    eff_adv: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Compute arXiv:2609.20807 Eq. 14 head+tail score-centered loss on one chunk."""
    assert support.logprobs is not None
    logits = chunk.logits
    num_tokens = logits.size(0)
    starts = support.offsets[positions]
    lengths = support.offsets[positions + 1] - starts
    rows = torch.repeat_interleave(
        torch.arange(num_tokens, device=logits.device), lengths
    )
    width = max(int(lengths.max().item()), 1)
    head_ids = support.ids.new_full((num_tokens, width), IGNORE_INDEX)
    head_logq = support.logprobs.new_zeros((num_tokens, width))
    if rows.numel():
        local_offsets = lengths.cumsum(0) - lengths
        cols = torch.arange(rows.numel(), device=logits.device) - local_offsets[rows]
        source = starts[rows] + cols
        head_ids[rows, cols] = support.ids[source]
        head_logq[rows, cols] = support.logprobs[source]

    target_ids = chunk.target_ids.masked_fill(lengths == 0, IGNORE_INDEX)
    all_ids = torch.cat((target_ids.unsqueeze(-1), head_ids), dim=-1)

    temperature = loss_config["sampling_temperature"]
    scaled = logits if temperature == 1.0 else logits / temperature
    selected = selected_logprobs(scaled, all_ids)
    sampled, train_head = selected[:, 0], selected[:, 1:]
    active = eff_adv != 0
    head_mask = (head_ids >= 0) & chunk.mask.unsqueeze(-1)

    t_head = torch.where(
        head_mask,
        torch.where(
            ~active.unsqueeze(-1) & torch.isnan(train_head), -torch.inf, train_head
        ),
        0.0,
    )
    with torch.no_grad():
        p = t_head.exp().masked_fill(~head_mask, 0.0)
        q = head_logq.exp().masked_fill(~head_mask, 0.0)
        p_mass = p.sum(-1)
        q_mass = q.sum(-1)
        eps = 1e-6
        rho = (1.0 - q_mass).clamp_min(eps) / (1.0 - p_mass).clamp_min(eps)
        raw_log_ratio = sampled - sampling
        log_ratio = torch.where(
            ~active & torch.isnan(raw_log_ratio), 0.0, raw_log_ratio
        )
        if loss_fn == "score_centered":
            head_mass = q
            alpha = rho
            weight = torch.ones_like(log_ratio)
        elif loss_fn == "score_centered_tis":
            tis_clip = float(loss_config.get("tis_clip", 2.0))
            head_mass = torch.minimum(p, tis_clip * q)
            alpha = (tis_clip * rho).clamp_max(1.0)
            weight = log_ratio.clamp(max=math.log(tis_clip)).exp()
        else:
            mis_low = float(loss_config.get("mis_low", 0.2))
            mis_high = float(loss_config.get("mis_high", 5.0))
            log_ratio_head = t_head - head_logq
            inside_head = (log_ratio_head >= math.log(mis_low)) & (
                log_ratio_head <= math.log(mis_high)
            )
            head_mass = torch.where(inside_head, p, 0.0)
            alpha = ((rho >= 1.0 / mis_high) & (rho <= 1.0 / mis_low)).to(p.dtype)
            weight = torch.where(
                active & torch.isnan(log_ratio),
                log_ratio,
                mis_weights(log_ratio, mis_low, mis_high),
            )
        residual = head_mass - alpha.unsqueeze(-1) * p

    scored_head = torch.where((residual != 0) & torch.isfinite(t_head), t_head, 0.0)
    correction = (residual * scored_head).sum(-1)
    scored_sample = torch.where((weight != 0) & torch.isfinite(sampled), sampled, 0.0)
    token_losses = torch.where(
        chunk.mask, -eff_adv * (weight * scored_sample - correction), 0.0
    )

    with torch.no_grad():
        entropy = _full_vocab_entropy(scaled, chunk.mask)
        head_kl = torch.where(q > 0, q * (head_logq - train_head), 0.0).sum(-1)
        q_tail = (1.0 - q_mass).clamp_min(0.0)
        tail_kl = torch.where(q_tail > 1e-6, q_tail * rho.clamp_min(1e-12).log(), 0.0)
        sampler_trainer_kl = torch.where(chunk.mask, head_kl + tail_kl, 0.0)
        diagnostics: dict[str, Tensor] = {
            "entropy": entropy,
            "sampler_trainer_kl": sampler_trainer_kl,
            "sc_train_head_mass": p_mass,
            "sc_rollout_head_mass": q_mass,
            "sc_tail_ratio": rho,
        }
        if loss_fn == "score_centered_tis":
            tis_clip = float(loss_config.get("tis_clip", 2.0))
            diagnostics["tis_clipped_fraction"] = (
                raw_log_ratio > math.log(tis_clip)
            ).float()
        elif loss_fn == "score_centered_mis":
            diagnostics["mis_masked_fraction"] = (weight == 0).float()
        else:
            diagnostics["mis_masked_fraction"] = (
                mis_weights(
                    raw_log_ratio,
                    float(loss_config.get("mis_low", 0.2)),
                    float(loss_config.get("mis_high", 5.0)),
                )
                == 0
            ).float()
    return sampled, token_losses, diagnostics
