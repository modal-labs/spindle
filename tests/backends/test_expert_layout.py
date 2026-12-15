import pytest

torch = pytest.importorskip("torch")

from spindle.backends.miles_runtime.expert_layout import restack_experts  # noqa: E402


def test_experts_are_fused_into_the_checkpoint_layout() -> None:
    prefix = "model.layers.0.mlp.experts"
    experts, intermediate, hidden = 2, 3, 4
    weights = {
        f"{prefix}.{e}.{proj}.weight": torch.randn(
            (hidden, intermediate) if proj == "down_proj" else (intermediate, hidden)
        )
        for e in range(experts)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    fused = dict(restack_experts([("norm", torch.ones(1)), *weights.items()], experts))

    assert list(fused) == ["norm", f"{prefix}.w13_weight", f"{prefix}.w2_weight"]
    w13 = fused[f"{prefix}.w13_weight"]
    assert w13.shape == (experts, 2 * intermediate, hidden)
    for e in range(experts):
        assert torch.equal(w13[e, 0::2], weights[f"{prefix}.{e}.gate_proj.weight"])
        assert torch.equal(w13[e, 1::2], weights[f"{prefix}.{e}.up_proj.weight"])
        assert torch.equal(
            fused[f"{prefix}.w2_weight"][e], weights[f"{prefix}.{e}.down_proj.weight"]
        )


def test_incomplete_expert_export_fails() -> None:
    weights = [("model.layers.0.mlp.experts.0.gate_proj.weight", torch.ones(1, 1))]
    with pytest.raises(RuntimeError, match="incomplete expert exports"):
        list(restack_experts(weights, 1))
