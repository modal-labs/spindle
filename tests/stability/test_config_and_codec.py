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
    assert stability_request_is_active({"routed_experts_start_len": 0}) is False
    assert stability_request_is_active({"routed_experts_start_len": 4}) is True
    assert (
        stability_request_is_active(StabilityInfo(routed_experts_start_len=4)) is True
    )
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


@pytest.mark.parametrize(
    ("request_payload", "recipe_policy", "expected_start", "error_match"),
    [
        ({"routed_experts": True, "routed_experts_start_len": 12}, "allowed", 12, None),
        ({"routed_experts": True, "routed_experts_start_len": 8}, "default", 8, None),
        ({"routed_experts": True, "routed_experts_start_len": 0}, "default", 0, None),
        ({"routed_experts_start_len": 0}, "default", None, None),
        (
            {"routed_experts_start_len": 8},
            "default",
            None,
            "requires routed_experts",
        ),
        (
            {"routed_experts": False, "routed_experts_start_len": 4},
            "default",
            None,
            "requires routed_experts",
        ),
        (
            {"routed_experts_start_len": 4},
            "allowed",
            None,
            "requires routed_experts",
        ),
        (
            {"routed_experts_start_len": 4},
            "off",
            None,
            r"routed_experts.*disabled",
        ),
        (
            {"routed_experts": True, "routed_experts_start_len": -1},
            "allowed",
            None,
            "non-negative integer",
        ),
        (
            {"routed_experts": True, "routed_experts_start_len": True},
            "allowed",
            None,
            "non-negative integer",
        ),
    ],
)
def test_routed_experts_start_len_resolution_and_validation(
    request_payload: dict[str, object],
    recipe_policy: str,
    expected_start: int | None,
    error_match: str | None,
) -> None:
    recipe = RecipeStabilityConfig(routed_experts=recipe_policy)  # type: ignore[arg-type]
    if error_match is not None:
        with pytest.raises(ValueError, match=error_match):
            resolve_capture_plan(request_payload, recipe)
    elif expected_start is None:
        assert resolve_capture_plan(request_payload, recipe) is None
    else:
        plan = resolve_capture_plan(request_payload, recipe)
        assert plan is not None
        assert plan.routed_experts is True
        assert plan.routed_experts_start_len == expected_start


def test_routed_experts_start_len_extract_pack_unpack_and_legacy_header() -> None:
    prompt = [10, 11, 12, 13, 14]
    response = [20, 21]
    # Suffix starting at index 3 covers prompt[3], prompt[4], response[0] -> 3 rows.
    routes = np.arange(3 * 2 * 4, dtype=np.uint8).reshape(3, 2, 4)
    plan = CapturePlan(routed_experts=True, routed_experts_start_len=3)
    captured = extract_captured_sequence(
        {
            "routed_experts": base64.b64encode(routes.tobytes()).decode("ascii"),
            "routed_experts_dtype": "uint8",
        },
        prompt,
        response,
        session_id="s-1",
        sequence_id="req:0",
        temperature=1.0,
        plan=plan,
        num_layers=2,
        experts_per_token=4,
    )
    assert captured.routed_experts_start_len == 3
    assert captured.routed_experts is not None
    np.testing.assert_array_equal(captured.routed_experts, routes)

    packed = pack_capture(captured, compression="zstd", bitpack_routes=True)
    assert packed.header["format_version"] == 2
    assert packed.header["routes_meta"]["start_len"] == 3
    restored = unpack_capture(packed.header, dict(packed.chunks))
    assert restored.routed_experts_start_len == 3
    assert restored.routed_experts is not None
    np.testing.assert_array_equal(restored.routed_experts, routes)

    # Full-sequence captures (start_len == 0) stay on format_version 1 and omit start_len.
    full_plan = CapturePlan(routed_experts=True)
    assert "routed_experts_start_len" not in full_plan.to_wire_dict()
    assert plan.to_wire_dict()["routed_experts_start_len"] == 3
    full_routes = np.arange(6 * 2 * 4, dtype=np.uint8).reshape(6, 2, 4)
    full_packed = pack_capture(
        CapturedSequence(
            sequence_id="req:full",
            session_id="s-1",
            created_at=1.0,
            prompt_tokens=np.asarray(prompt, dtype=np.int64),
            response_tokens=np.asarray(response, dtype=np.int64),
            temperature=1.0,
            routed_experts=full_routes,
        ),
        compression="zstd",
        bitpack_routes=True,
    )
    assert full_packed.header["format_version"] == 1
    assert "start_len" not in full_packed.header["routes_meta"]
    assert (
        unpack_capture(
            full_packed.header, dict(full_packed.chunks)
        ).routed_experts_start_len
        == 0
    )

    # start_len == 1 must not silently drop a row if an older server ignores start_len.
    with pytest.raises(ValueError, match="expected 5 rows"):
        extract_captured_sequence(
            {
                "routed_experts": base64.b64encode(full_routes.tobytes()).decode(
                    "ascii"
                ),
                "routed_experts_dtype": "uint8",
            },
            prompt,
            response,
            session_id="s-1",
            sequence_id="req:stale-server",
            temperature=1.0,
            plan=CapturePlan(routed_experts=True, routed_experts_start_len=1),
            num_layers=2,
            experts_per_token=4,
        )

    # start_len == len(prompt) with 1 response token produces 0 rows and accepts empty "".
    zero_plan = CapturePlan(routed_experts=True, routed_experts_start_len=len(prompt))
    zero_captured = extract_captured_sequence(
        {"routed_experts": "", "routed_experts_dtype": "uint8"},
        prompt,
        [20],
        session_id="s-1",
        sequence_id="req:1",
        temperature=1.0,
        plan=zero_plan,
        num_layers=2,
        experts_per_token=4,
    )
    assert zero_captured.routed_experts_start_len == len(prompt)
    assert zero_captured.routed_experts is not None
    assert zero_captured.routed_experts.shape == (0, 2, 4)

    # start_len > len(prompt) is rejected.
    with pytest.raises(ValueError, match="exceeds prompt length"):
        extract_captured_sequence(
            {"routed_experts": "", "routed_experts_dtype": "uint8"},
            prompt,
            response,
            session_id="s-1",
            sequence_id="req:2",
            temperature=1.0,
            plan=CapturePlan(
                routed_experts=True, routed_experts_start_len=len(prompt) + 1
            ),
            num_layers=2,
            experts_per_token=4,
        )


def test_partial_top_k_capture_roundtrip_and_tail_validation() -> None:
    prompt = [1, 2, 3]
    # Token 10 is in the head; token 99 is in the tail (outside the head).
    response = [10, 99]
    meta = {
        "output_token_sampling_mask": [[10, 20], [11, 21]],
        "output_token_sampling_logprobs": [
            [math.log(0.6), math.log(0.25)],
            [math.log(0.5), math.log(0.3)],
        ],
        "output_token_sampling_selected_logprobs": [math.log(0.6), math.log(0.05)],
        "cached_tokens": 1,
    }
    plan = CapturePlan(
        sampling_mask=True,
        sampling_probabilities=True,
        sampling_probabilities_mode="top_k",
    )
    captured = extract_captured_sequence(
        meta,
        prompt,
        response,
        session_id="s-1",
        sequence_id="req:0",
        temperature=0.9,
        plan=plan,
        strip_meta=True,
    )
    assert list(meta.keys()) == ["cached_tokens"]
    assert captured.sampling_mask_partial is True
    packed = pack_capture(captured)
    assert packed.header["format_version"] == 3
    restored = unpack_capture(packed.header, dict(packed.chunks))
    assert restored.sampling_mask_partial is True
    np.testing.assert_allclose(
        restored.sampling_logprobs,
        [math.log(0.6), math.log(0.05)],
        rtol=1e-6,  # type: ignore[arg-type]
    )

    # Missing selected logprobs (e.g. older SGLang) and impossible tail mass fail loudly.
    with pytest.raises(ValueError, match="output_token_sampling_selected_logprobs"):
        extract_captured_sequence(
            {
                "output_token_sampling_mask": [[10, 20], [11, 21]],
                "output_token_sampling_logprobs": [
                    [math.log(0.6), math.log(0.25)],
                    [math.log(0.5), math.log(0.3)],
                ],
            },
            prompt,
            response,
            session_id="s-1",
            sequence_id="req:missing",
            temperature=0.9,
            plan=plan,
        )
    with pytest.raises(ValueError, match="exceeds remaining tail mass"):
        extract_captured_sequence(
            {
                "output_token_sampling_mask": [[10, 20], [11, 21]],
                "output_token_sampling_logprobs": [
                    [math.log(0.6), math.log(0.25)],
                    [math.log(0.5), math.log(0.3)],
                ],
                "output_token_sampling_selected_logprobs": [
                    math.log(0.6),
                    math.log(0.35),
                ],
            },
            prompt,
            response,
            session_id="s-1",
            sequence_id="req:bad-tail",
            temperature=0.9,
            plan=plan,
        )


def test_top_k_mode_interacts_cleanly_with_opt_in_and_sampling_params() -> None:
    # Modifier-only request must remain active so resolve_capture_plan rejects it (HTTP 400).
    assert stability_request_is_active({"sampling_probabilities_mode": "top_k"}) is True
    assert (
        stability_request_is_active(StabilityInfo(sampling_probabilities_mode="top_k"))
        is True
    )

    allowed_recipe = RecipeStabilityConfig(
        sampling_mask="allowed",
        sampling_probabilities="allowed",
    )
    with pytest.raises(ValueError, match="requires sampling_probabilities capture"):
        resolve_capture_plan({"sampling_probabilities_mode": "top_k"}, allowed_recipe)

    # Auto mode routes unfiltered -> top_k and bounded filtered -> support, rejecting unbounded top_p.
    plan_unfiltered = resolve_capture_plan(
        {"sampling_probabilities": True},
        allowed_recipe,
        sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 1.0},
    )
    assert plan_unfiltered is not None
    assert plan_unfiltered.sampling_probabilities_mode == "top_k"

    plan_filtered = resolve_capture_plan(
        {"sampling_probabilities": True},
        allowed_recipe,
        sampling_params={"temperature": 1.0, "top_k": 64, "top_p": 0.95},
    )
    assert plan_filtered is not None
    assert plan_filtered.sampling_probabilities_mode == "support"

    with pytest.raises(ValueError, match="bounded top_k"):
        resolve_capture_plan(
            {"sampling_probabilities": True},
            allowed_recipe,
            sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 0.95},
        )

    # Explicit top_k mode rejects any filtering (top_p < 1, top_k > 0, min_p > 0, greedy temp < 1e-6).
    for bad_params in (
        {"temperature": 1.0, "top_k": -1, "top_p": 0.95},
        {"temperature": 1.0, "top_k": 64, "top_p": 1.0},
        {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "min_p": 0.05},
        {"temperature": 0.0, "top_k": -1, "top_p": 1.0},
        {"temperature": 5e-7, "top_k": -1, "top_p": 1.0},
    ):
        with pytest.raises(ValueError, match="requires unfiltered sampling"):
            resolve_capture_plan(
                {
                    "sampling_probabilities": True,
                    "sampling_probabilities_mode": "top_k",
                },
                allowed_recipe,
                sampling_params=bad_params,
            )

    # top_k=0 and negative temperatures fail fast at planning time (matching SGLang).
    with pytest.raises(ValueError, match="top_k must be -1"):
        resolve_capture_plan(
            {"sampling_probabilities": True},
            allowed_recipe,
            sampling_params={"temperature": 1.0, "top_k": 0, "top_p": 1.0},
        )
    with pytest.raises(ValueError, match="temperature must be a finite non-negative"):
        resolve_capture_plan(
            {"sampling_probabilities": True},
            allowed_recipe,
            sampling_params={"temperature": -0.5, "top_k": -1, "top_p": 1.0},
        )

    # Pinned recipe policy and pools without head+tail reject top_k mode at sample time.
    pinned_support = RecipeStabilityConfig(
        sampling_mask="allowed",
        sampling_probabilities="allowed",
        sampling_probabilities_mode="support",
    )
    with pytest.raises(ValueError, match="pinned to 'support'"):
        resolve_capture_plan(
            {"sampling_probabilities": True, "sampling_probabilities_mode": "top_k"},
            pinned_support,
            sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 1.0},
        )
    with pytest.raises(
        ValueError, match=r"Megatron or speculative pools.*Use 'support'"
    ):
        resolve_capture_plan(
            {"sampling_probabilities": True, "sampling_probabilities_mode": "top_k"},
            allowed_recipe,
            sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 1.0},
            supports_head_tail=False,
        )
    with pytest.raises(ValueError, match="requires greedy sampling or bounded top_k"):
        resolve_capture_plan(
            {"sampling_probabilities": True},
            allowed_recipe,
            sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 1.0},
            supports_head_tail=False,
        )

    # Legacy sampling_mask_top_k recipes still reject caller top_k > 4096 and cap config <= 4096.
    legacy_recipe = RecipeStabilityConfig(
        sampling_mask="allowed",
        sampling_probabilities="allowed",
        sampling_mask_top_k=64,
    )
    with pytest.raises(ValueError, match=r"bounded top_k \(1\.\.4096\)"):
        resolve_capture_plan(
            {"sampling_probabilities": True},
            legacy_recipe,
            sampling_params={"temperature": 1.0, "top_k": 10000, "top_p": 1.0},
        )
    with pytest.raises(ValueError):
        RecipeStabilityConfig(
            sampling_mask="allowed",
            sampling_mask_top_k=5000,
        )

    # Bare record_stability_info=True works with default top_k / auto recipes without crashing.
    default_top_k_recipe = RecipeStabilityConfig(
        sampling_mask="default",
        sampling_probabilities="default",
        sampling_probabilities_mode="top_k",
    )
    bare_plan = resolve_capture_plan(
        True,
        default_top_k_recipe,
        sampling_params={"temperature": 1.0, "top_k": -1, "top_p": 1.0},
    )
    assert bare_plan is not None
    assert bare_plan.sampling_probabilities is True
    assert bare_plan.sampling_probabilities_mode == "top_k"
