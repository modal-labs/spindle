"""Score centering and sampler-support replay losses for the Loom backend."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from loom import IGNORE_INDEX
from loom.layers.head import selected_logprobs
from torch import Tensor

from .score_centering import (
    is_head_tail,
    mis_weights,
    policy_objective,
    replay_logprobs,
)

_ENTROPY_SUBCHUNK_ROWS = 512


@torch.no_grad()
def _full_vocab_entropy(logits: Tensor, active: Tensor) -> Tensor:
    entropy = logits.new_zeros(logits.size(0), dtype=torch.float32)
    for rows in active.nonzero().flatten().split(_ENTROPY_SUBCHUNK_ROWS):
        log_p = torch.nn.functional.log_softmax(logits.index_select(0, rows), dim=-1)
        p = log_p.exp()
        entropy[rows] = -torch.where(p > 0, p * log_p, 0.0).sum(dim=-1)
    return entropy


def _head_tail_replay_chunk(
    logits: Tensor,
    *,
    positions: Tensor,
    labels: Tensor,
    weights: Tensor,
    sampling_logprobs: Tensor,
    advantages: Tensor,
    sampling_mask_ids: Tensor,
    sampling_mask_offsets: Tensor,
    sampling_mask_logprobs: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Compute arXiv:2609.20807 Eq. 14 head+tail score-centered loss on one chunk."""
    logits = logits.reshape(-1, logits.shape[-1])
    num_tokens, vocab_size = logits.shape
    starts = sampling_mask_offsets[positions]
    lengths = sampling_mask_offsets[positions + 1] - starts
    rows = torch.repeat_interleave(
        torch.arange(num_tokens, device=logits.device), lengths
    )
    local_offsets = lengths.cumsum(0) - lengths
    flat = torch.arange(rows.numel(), device=logits.device)
    source = starts[rows] + flat - local_offsets[rows]
    k_max = int(lengths.max().item()) if lengths.numel() else 0
    width = max(k_max, 1)
    head_ids = sampling_mask_ids.new_full((num_tokens, width), IGNORE_INDEX)
    head_logq = logits.new_zeros((num_tokens, width), dtype=torch.float32)
    if rows.numel():
        cols = flat - local_offsets[rows]
        head_ids[rows, cols] = sampling_mask_ids[source]
        head_logq[rows, cols] = sampling_mask_logprobs[source]

    flat_labels = labels.reshape(-1)
    valid_target = (lengths > 0) & (flat_labels >= 0) & (flat_labels < vocab_size)
    target_ids = torch.where(valid_target, flat_labels, IGNORE_INDEX)
    all_ids = torch.cat((target_ids.unsqueeze(-1), head_ids), dim=-1)

    temperature = float(loss_config.get("sampling_temperature", 1.0))
    scaled = logits.float() if temperature == 1.0 else logits.float() / temperature
    selected = selected_logprobs(scaled, all_ids)
    sampled = selected[:, 0].float()
    train_head = selected[:, 1:].float()
    w = weights.float().reshape(-1)
    active_w = w.ne(0)
    rollout_f32 = torch.where(active_w, sampling_logprobs.float().reshape(-1), 0.0)
    safe_adv = torch.where(active_w, advantages.float().reshape(-1), 0.0)
    eff_adv = (safe_adv * w).detach()
    active = eff_adv != 0
    head_mask = (head_ids >= 0) & active_w.unsqueeze(-1)

    t_head = torch.where(
        head_mask,
        torch.where(
            ~active.unsqueeze(-1) & torch.isnan(train_head), -torch.inf, train_head
        ),
        0.0,
    )
    r_head = torch.where(
        head_mask,
        torch.where(
            ~active.unsqueeze(-1) & torch.isnan(head_logq), -torch.inf, head_logq
        ),
        0.0,
    )
    with torch.no_grad():
        p = t_head.detach().exp().masked_fill(~head_mask, 0.0)
        q = r_head.detach().exp().masked_fill(~head_mask, 0.0)
        p_mass = p.sum(-1)
        q_mass = q.sum(-1)
        eps = 1e-6
        rho = (1.0 - q_mass).clamp_min(eps) / (1.0 - p_mass).clamp_min(eps)
        log_ratio_head = t_head.detach() - r_head.detach()
        raw_log_ratio = sampled.detach() - rollout_f32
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
            inside_head = (log_ratio_head >= math.log(mis_low)) & (
                log_ratio_head <= math.log(mis_high)
            )
            head_mass = torch.where(inside_head, p, 0.0)
            alpha = ((rho >= 1.0 / mis_high) & (rho <= 1.0 / mis_low)).to(p.dtype)
            inside = (log_ratio >= math.log(mis_low)) & (
                log_ratio <= math.log(mis_high)
            )
            weight = torch.where(
                active & torch.isnan(log_ratio),
                log_ratio,
                torch.where(inside, log_ratio.clamp(max=math.log(mis_high)).exp(), 0.0),
            )
        residual = head_mass - alpha.unsqueeze(-1) * p

    scored_head = torch.where((residual != 0) & torch.isfinite(t_head), t_head, 0.0)
    correction = (residual * scored_head).sum(-1)
    scored_sample = torch.where((weight != 0) & torch.isfinite(sampled), sampled, 0.0)
    token_losses = torch.where(
        active_w, -eff_adv * (weight * scored_sample - correction), 0.0
    )

    with torch.no_grad():
        active_tokens = active_w & (lengths > 0)
        entropy = _full_vocab_entropy(scaled, active_tokens)
        q_head = torch.where(head_mask, head_logq.exp(), 0.0)
        head_kl = torch.where(
            head_mask & (q_head > 0), q_head * (head_logq - train_head.detach()), 0.0
        ).sum(-1)
        q_tail = (1.0 - q_mass).clamp_min(0.0)
        tail_kl = torch.where(q_tail > 1e-6, q_tail * rho.clamp_min(1e-12).log(), 0.0)
        sampler_trainer_kl = torch.where(active_tokens, head_kl + tail_kl, 0.0)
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
                (sampled.detach() - rollout_f32) > math.log(tis_clip)
            ).float()
        elif loss_fn == "score_centered_mis":
            diagnostics["mis_masked_fraction"] = (weight == 0).float()
        else:
            diagnostics["mis_masked_fraction"] = (
                mis_weights(
                    sampled.detach() - rollout_f32,
                    float(loss_config.get("mis_low", 0.2)),
                    float(loss_config.get("mis_high", 5.0)),
                )
                == 0
            ).float()
    return sampled, token_losses, diagnostics


def compute_replay_loss_chunk(
    logits: Tensor,
    *,
    positions: Tensor,
    labels: Tensor,
    weights: Tensor,
    sampling_logprobs: Tensor,
    advantages: Tensor,
    sampling_mask_ids: Tensor,
    sampling_mask_offsets: Tensor,
    sampling_mask_logprobs: Tensor,
    loss_fn: str,
    loss_config: Mapping[str, float],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Compute exact-support or head+tail replay loss and diagnostics on one chunk."""
    if is_head_tail(loss_config):
        return _head_tail_replay_chunk(
            logits,
            positions=positions,
            labels=labels,
            weights=weights,
            sampling_logprobs=sampling_logprobs,
            advantages=advantages,
            sampling_mask_ids=sampling_mask_ids,
            sampling_mask_offsets=sampling_mask_offsets,
            sampling_mask_logprobs=sampling_mask_logprobs,
            loss_fn=loss_fn,
            loss_config=loss_config,
        )
    w = weights.float().reshape(-1)
    active_w = w.ne(0)
    safe_old_lp = torch.where(active_w, sampling_logprobs.float().reshape(-1), 0.0)
    safe_adv = torch.where(active_w, advantages.float().reshape(-1), 0.0)
    local_batch: dict[str, Any] = {
        "token_indices": positions,
        "labels": labels,
        "sampling_logprobs": safe_old_lp,
        "sampling_mask_ids": sampling_mask_ids,
        "sampling_mask_offsets": sampling_mask_offsets,
        "loss_name": loss_fn,
        "loss_config": loss_config,
    }
    if loss_fn != "mis":
        local_batch["sampling_mask_logprobs"] = sampling_mask_logprobs
    sampled, correction, diagnostics = replay_logprobs(logits, local_batch)
    objective = policy_objective(sampled, correction, safe_old_lp, loss_fn, loss_config)
    token_losses = torch.where(active_w, -objective * safe_adv * w, 0.0)
    return sampled, token_losses, diagnostics
