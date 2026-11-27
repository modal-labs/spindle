from __future__ import annotations

import base64
import math

import numpy as np
import pytest

from spindle.stability import (
    CapturePlan,
    CapturedSequence,
    RecipeStabilityConfig,
    StabilityInfo,
    extract_captured_sequence,
    header_is_expired,
    needed_chunk_keys,
    pack_bits_u16,
    pack_capture,
    parse_stability_request,
    resolve_capture_plan,
    serialize_stability_request,
    stability_request_is_active,
    unpack_bits_u16,
    unpack_capture,
)


@pytest.mark.parametrize(
    ("recipe_policy", "client_choice", "expected"),
    [
        ("off", None, False),
        ("off", False, False),
        ("allowed", None, False),
        ("allowed", False, False),
        ("allowed", True, True),
        ("default", None, False),
        ("default", True, True),
        ("default", False, False),
    ],
)
def test_policy_resolution_matrix(
    recipe_policy: str,
    client_choice: bool | None,
    expected: bool,
) -> None:
    recipe = RecipeStabilityConfig(routed_experts=recipe_policy)  # type: ignore[arg-type]
    plan = resolve_capture_plan(StabilityInfo(routed_experts=client_choice), recipe)
    if expected:
        assert plan is not None
        assert plan.routed_experts is True
    else:
        assert plan is None


def test_policy_off_and_false_or_none_behavior() -> None:
    off_recipe = RecipeStabilityConfig(routed_experts="off")
    with pytest.raises(ValueError, match=r"routed_experts.*disabled"):
        resolve_capture_plan({"routed_experts": True}, off_recipe)
    with pytest.raises(ValueError, match="disabled on this deployment"):
        resolve_capture_plan(True, off_recipe)

    allowed_recipe = RecipeStabilityConfig(
        routed_experts="allowed", sampling_mask="allowed"
    )
    with pytest.raises(
        ValueError,
        match=r"no default stability fields enabled.*routed_experts, sampling_mask",
    ):
        resolve_capture_plan(True, allowed_recipe)

    default_recipe = RecipeStabilityConfig(
        routed_experts="default",
        sampling_mask="allowed",
        sampling_probabilities="allowed",
    )
    assert resolve_capture_plan(False, default_recipe) is None
    assert resolve_capture_plan(None, default_recipe) is None
    assert resolve_capture_plan(StabilityInfo(), default_recipe) is None
    assert resolve_capture_plan({}, default_recipe) is None

    default_plan = resolve_capture_plan(True, default_recipe)
    assert default_plan is not None
    assert default_plan.routed_experts is True
    assert default_plan.sampling_mask is False
    assert default_plan.sampling_probabilities is False

    # Explicit StabilityInfo never piggybacks on unrelated recipe 'default' fields.
    explicit_plan = resolve_capture_plan(
        StabilityInfo(sampling_probabilities=True), default_recipe
    )
    assert explicit_plan is not None
    assert explicit_plan.sampling_probabilities is True
    assert explicit_plan.sampling_mask is True
    assert explicit_plan.routed_experts is False

    prob_default_recipe = RecipeStabilityConfig(
        sampling_mask="allowed", sampling_probabilities="default"
    )
    prob_default_plan = resolve_capture_plan(True, prob_default_recipe)
    assert prob_default_plan is not None
    assert prob_default_plan.sampling_probabilities is True
    assert prob_default_plan.sampling_mask is True


def test_parse_serialize_and_active_stability_request() -> None:
    assert parse_stability_request(True) is True
    assert parse_stability_request(False) is None
    assert parse_stability_request(None) is None
    assert parse_stability_request({}) == StabilityInfo()
    assert parse_stability_request({"routed_experts": True}) == StabilityInfo(
        routed_experts=True
    )

    assert stability_request_is_active(True) is True
    assert stability_request_is_active(False) is False
    assert stability_request_is_active(None) is False
    assert stability_request_is_active({}) is False
    assert stability_request_is_active(StabilityInfo()) is False
    assert stability_request_is_active({"routed_experts": False}) is False
    assert stability_request_is_active({"routed_experts": True}) is True
    assert (
        stability_request_is_active(StabilityInfo(sampling_probabilities=True)) is True
    )

    assert serialize_stability_request(True) is True
    assert serialize_stability_request(False) is False
    assert serialize_stability_request(None) is False
    assert serialize_stability_request(StabilityInfo()) == {}
    assert serialize_stability_request({}) == {}
    assert serialize_stability_request(StabilityInfo(sampling_probabilities=True)) == {
        "sampling_probabilities": True
    }


def test_sampling_probabilities_implies_mask_and_rejects_contradictions() -> None:
    recipe = RecipeStabilityConfig(
        sampling_mask="allowed",
        sampling_probabilities="allowed",
        sampling_mask_top_k=64,
        ttl_seconds=3600,
    )
    plan = resolve_capture_plan({"sampling_probabilities": True}, recipe)
    assert plan is not None
    assert plan.sampling_probabilities is True
    assert plan.sampling_mask is True
    assert plan.sampling_mask_top_k == 64
    assert plan.ttl_seconds == 3600

    with pytest.raises(ValueError, match="requires sampling_mask"):
        resolve_capture_plan(
            {"sampling_probabilities": True, "sampling_mask": False}, recipe
        )

    for policy in ("allowed", "default"):
        with pytest.raises(
            ValueError,
            match=r"sampling_probabilities requires sampling_mask",
        ):
            RecipeStabilityConfig(
                sampling_mask="off",
                sampling_probabilities=policy,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("bits", [9, 10, 12, 15])
@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 1023, 4096])
def test_bitpack_u16_roundtrip(bits: int, count: int) -> None:
    rng = np.random.default_rng(bits * 1000 + count)
    values = rng.integers(0, 1 << bits, size=count, dtype=np.uint16)
    packed = pack_bits_u16(values, bits)
    expected_bytes = ((count + 7) // 8) * bits if count else 0
    assert len(packed) == expected_bytes
    restored = unpack_bits_u16(packed, count, bits)
    assert restored.dtype == np.int16
    np.testing.assert_array_equal(restored, values.astype(np.int16))


@pytest.mark.parametrize("compression", ["none", "zstd"])
@pytest.mark.parametrize(
    ("max_expert", "expected_encoding", "expected_dtype"),
    [
        (127, "uint8", np.int16),
        (287, "bitpack", np.int16),
        (-1, "int16", np.int16),
        (40_000, "uint16", np.int32),
    ],
)
def test_pack_unpack_chunked_and_selective_fields(
    compression: str,
    max_expert: int,
    expected_encoding: str,
    expected_dtype: type,
) -> None:
    rng = np.random.default_rng(42)
    prompt = np.arange(10, 26, dtype=np.int64)
    response = np.arange(100, 132, dtype=np.int64)
    n_input = prompt.size + response.size - 1
    if max_expert < 0:
        routes = np.full((n_input, 4, 8), -1, dtype=np.int16)
        routes[:10] = rng.integers(0, 288, size=(10, 4, 8), dtype=np.int16)
    else:
        routes = rng.integers(0, max_expert + 1, size=(n_input, 4, 8), dtype=np.int32)
        routes[0, 0, 0] = max_expert

    mask_ids = []
    offsets = [0]
    mask_lps = []
    chosen_lps = []
    for tok in response:
        support = [int(tok), int(tok) + 1, int(tok) + 2, int(tok) + 3]
        probs = [0.4, 0.3, 0.2, 0.1]
        lps = [math.log(p) for p in probs]
        mask_ids.extend(support)
        offsets.append(len(mask_ids))
        mask_lps.extend(lps)
        chosen_lps.append(lps[0])

    seq = CapturedSequence(
        sequence_id="req-1:0",
        session_id="sess-1",
        created_at=1234.5,
        prompt_tokens=prompt,
        response_tokens=response,
        temperature=0.8,
        routed_experts=routes,
        sampling_mask_ids=np.asarray(mask_ids, dtype=np.int64),
        sampling_mask_offsets=np.asarray(offsets, dtype=np.int64),
        sampling_mask_logprobs=np.asarray(mask_lps, dtype=np.float32),
        sampling_logprobs=np.asarray(chosen_lps, dtype=np.float32),
        ttl_seconds=600.0,
    )

    packed = pack_capture(
        seq,
        target_chunk_bytes=1024,
        compression=compression,  # type: ignore[arg-type]
    )
    assert len(packed.chunks) >= 3
    assert packed.header["routes_meta"]["encoding"] == expected_encoding
    assert packed.header["expires_at"] == pytest.approx(1834.5)
    assert not header_is_expired(packed.header, 1800.0)
    assert header_is_expired(packed.header, 1900.0)

    chunk_map = dict(packed.chunks)
    full = unpack_capture(packed.header, chunk_map)
    assert full.routed_experts is not None
    assert full.routed_experts.dtype == expected_dtype
    np.testing.assert_array_equal(full.prompt_tokens, prompt)
    np.testing.assert_array_equal(full.response_tokens, response)
    np.testing.assert_array_equal(full.routed_experts, routes)
    np.testing.assert_array_equal(full.sampling_mask_ids, seq.sampling_mask_ids)  # type: ignore[arg-type]
    np.testing.assert_array_equal(
        full.sampling_mask_offsets,
        seq.sampling_mask_offsets,  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(
        full.sampling_mask_logprobs,
        seq.sampling_mask_logprobs,
        rtol=1e-6,  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(
        full.sampling_logprobs,
        seq.sampling_logprobs,
        rtol=1e-6,  # type: ignore[arg-type]
    )

    # Selective read: requesting only sampling_mask skips route and mask_probs chunks.
    mask_keys = needed_chunk_keys(packed.header, {"sampling_mask"})
    assert all(k.startswith("mask:") for k in mask_keys)
    partial = unpack_capture(
        packed.header,
        {k: chunk_map[k] for k in mask_keys},
        fields={"sampling_mask"},
    )
    assert partial.routed_experts is None
    assert partial.sampling_mask_logprobs is None
    np.testing.assert_array_equal(partial.sampling_mask_ids, seq.sampling_mask_ids)  # type: ignore[arg-type]
    assert "routed_experts" in partial.recorded_fields


def test_extract_captured_sequence_strips_raw_sglang_meta() -> None:
    prompt = [1, 2, 3]
    response = [10, 11]
    routes = np.arange(4 * 2 * 4, dtype="<i2").reshape(4, 2, 4)
    meta = {
        "routed_experts": base64.b64encode(routes.tobytes()).decode("ascii"),
        "routed_experts_dtype": "int16",
        "output_token_sampling_mask": [[10, 20], [11, 21]],
        "output_token_sampling_logprobs": [
            [math.log(0.7), math.log(0.3)],
            [math.log(0.6), math.log(0.4)],
        ],
        "cached_tokens": 2,
    }
    plan = CapturePlan(
        routed_experts=True,
        sampling_mask=True,
        sampling_probabilities=True,
        ttl_seconds=1800,
    )
    captured = extract_captured_sequence(
        meta,
        prompt,
        response,
        session_id="s-1",
        sequence_id="req:0",
        temperature=0.7,
        plan=plan,
        num_layers=2,
        experts_per_token=4,
        strip_meta=True,
    )
    assert list(meta.keys()) == ["cached_tokens"]
    assert captured.routed_experts is not None
    assert captured.routed_experts.dtype == np.int16
    assert captured.routed_experts.shape == (4, 2, 4)
    np.testing.assert_array_equal(captured.routed_experts, routes)
    assert captured.sampling_mask_logprobs is not None
    assert captured.ttl_seconds == 1800.0
