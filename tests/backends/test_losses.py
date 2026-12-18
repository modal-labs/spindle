from __future__ import annotations

import math

import pytest
import torch

from spindle.backends.losses import policy_terms


@pytest.mark.parametrize("loss,clipped", [("ppo", (1.2, -0.8)), ("dppo", (0.0, 0.0))])
def test_extreme_policy_ratios(loss: str, clipped: tuple[float, float]) -> None:
    logp = torch.tensor([-1.0, -1000.0, -1.0, -1.0, -1.0, -2.0], requires_grad=True)
    logq = torch.tensor([-1000.0, -1.0, -1.0, -1.0, -2.0, -1.0])
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    terms = policy_terms(logp, logq, advantages, loss, {})
    terms.sum().backward()
    active = [1.0, -1.0, -math.e, 1.0 / math.e]
    torch.testing.assert_close(terms, torch.tensor([*clipped, *active]))
    torch.testing.assert_close(logp.grad, torch.tensor([0.0, 0.0, *active]))
