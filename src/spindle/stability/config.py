"""Stability info request types, recipe policy, and capture plan resolution."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

StabilityFieldPolicy = Literal["off", "allowed", "default"]
SamplingProbabilitiesMode = Literal["support", "top_k"]
RecipeSamplingProbabilitiesMode = Literal["auto", "support", "top_k"]
StabilityField = Literal[
    "routed_experts",
    "sampling_mask",
    "sampling_probabilities",
]

STABILITY_FIELDS: tuple[StabilityField, ...] = (
    "routed_experts",
    "sampling_mask",
    "sampling_probabilities",
)
DEFAULT_CAPTURE_TTL_SECONDS = 86_400
MAX_SAMPLING_MASK_SUPPORT_TOKENS = 4096
# Matches SGLang's SamplingParams _SAMPLING_EPS greedy threshold.
SGLANG_GREEDY_TEMP_EPS = 1e-6


def _validate_start_len(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("routed_experts_start_len must be a non-negative integer")
    return value


def sampling_filter_state(
    sampling_params: Mapping[str, Any],
) -> tuple[bool, bool, int | None, bool]:
    """Return (is_filtered, is_greedy, top_k_int, has_bounded_support_top_k)."""
    raw_temp = sampling_params.get("temperature")
    raw_top_k = sampling_params.get("top_k")
    raw_top_p = sampling_params.get("top_p")
    raw_min_p = sampling_params.get("min_p")

    is_greedy = False
    if raw_temp is not None:
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            raise ValueError("temperature must be a finite non-negative number")
        temp = float(raw_temp)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError("temperature must be a finite non-negative number")
        is_greedy = temp < SGLANG_GREEDY_TEMP_EPS

    top_k_int: int | None = None
    if raw_top_k is not None:
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
            raise ValueError("top_k must be -1 (disabled) or at least 1")
        if raw_top_k != -1 and raw_top_k < 1:
            raise ValueError(
                f"top_k must be -1 (disabled) or at least 1; got {raw_top_k}"
            )
        top_k_int = raw_top_k

    has_top_k = top_k_int is not None and top_k_int > 0
    has_top_p = False
    if raw_top_p is not None:
        if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
            raise ValueError("top_p must be a finite number in (0, 1]")
        top_p = float(raw_top_p)
        if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be a finite number in (0, 1]")
        has_top_p = top_p < 1.0

    has_min_p = False
    if raw_min_p is not None:
        if isinstance(raw_min_p, bool) or not isinstance(raw_min_p, (int, float)):
            raise ValueError("min_p must be a finite number in [0, 1]")
        min_p = float(raw_min_p)
        if not math.isfinite(min_p) or not (0.0 <= min_p <= 1.0):
            raise ValueError("min_p must be a finite number in [0, 1]")
        has_min_p = min_p > 0.0

    is_filtered = is_greedy or has_top_k or has_top_p or has_min_p
    has_bounded_support = is_greedy or (
        top_k_int is not None
        and (top_k_int == 1 or 1 < top_k_int <= MAX_SAMPLING_MASK_SUPPORT_TOKENS)
    )
    return is_filtered, is_greedy, top_k_int, has_bounded_support


class StabilityInfo(BaseModel):
    """Per-field client request for server-side stability info capture.

    Omitted or None fields are not captured; recipe 'default' policies apply
    only to bare record_stability_info=True.
    """

    model_config = ConfigDict(extra="forbid")

    routed_experts: bool | None = None
    routed_experts_start_len: int | None = None
    sampling_mask: bool | None = None
    sampling_probabilities: bool | None = None
    sampling_probabilities_mode: SamplingProbabilitiesMode | None = None

    @field_validator("routed_experts_start_len", mode="before")
    @classmethod
    def _check_start_len(cls, value: object) -> int | None:
        return _validate_start_len(value)


class RecipeStabilityConfig(BaseModel):
    """Deployment recipe settings controlling which stability fields may be captured."""

    model_config = ConfigDict(extra="forbid")

    routed_experts: StabilityFieldPolicy = "off"
    sampling_mask: StabilityFieldPolicy = "off"
    sampling_probabilities: StabilityFieldPolicy = "off"
    sampling_probabilities_mode: RecipeSamplingProbabilitiesMode = "auto"
    sampling_mask_top_k: int | None = Field(
        default=None, ge=1, le=MAX_SAMPLING_MASK_SUPPORT_TOKENS
    )
    ttl_seconds: int = Field(default=DEFAULT_CAPTURE_TTL_SECONDS, ge=1)

    @model_validator(mode="after")
    def _validate_policy_consistency(self) -> RecipeStabilityConfig:
        if self.sampling_probabilities != "off" and self.sampling_mask == "off":
            raise ValueError(
                "stability_info.sampling_probabilities requires "
                "sampling_mask to be 'allowed' or 'default'"
            )
        if (
            self.sampling_probabilities_mode == "top_k"
            and self.sampling_probabilities == "off"
        ):
            raise ValueError(
                "stability_info.sampling_probabilities_mode='top_k' requires "
                "sampling_probabilities to be 'allowed' or 'default'"
            )
        return self


class CapturePlan(BaseModel):
    """Resolved server-side capture flags for one sampling request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    routed_experts: bool = False
    routed_experts_start_len: int = Field(default=0, ge=0)
    sampling_mask: bool = False
    sampling_probabilities: bool = False
    sampling_probabilities_mode: SamplingProbabilitiesMode = "support"
    use_output_top_logprobs: bool = False
    sampling_mask_top_k: int | None = None
    ttl_seconds: int = Field(default=DEFAULT_CAPTURE_TTL_SECONDS, ge=1)

    @field_validator("routed_experts_start_len", mode="before")
    @classmethod
    def _check_start_len(cls, value: object) -> int:
        validated = _validate_start_len(value)
        if validated is None:
            raise ValueError("routed_experts_start_len must be a non-negative integer")
        return validated

    @property
    def any_enabled(self) -> bool:
        return self.routed_experts or self.sampling_mask or self.sampling_probabilities

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize for internal task/sidecar wire payloads, omitting defaults."""
        exclude: set[str] = set()
        if not self.use_output_top_logprobs:
            exclude.add("use_output_top_logprobs")
        if self.routed_experts_start_len == 0:
            exclude.add("routed_experts_start_len")
        if self.sampling_probabilities_mode == "support":
            exclude.add("sampling_probabilities_mode")
        return self.model_dump(mode="json", exclude=exclude or None)


StabilityRequest = bool | Mapping[str, Any] | StabilityInfo | None


def parse_stability_request(
    value: StabilityRequest,
) -> Literal[True] | StabilityInfo | None:
    """Normalize duck-typed record_stability_info to True, StabilityInfo, or None."""
    if value is None or value is False:
        return None
    if value is True:
        return True
    if isinstance(value, StabilityInfo):
        return value.model_copy()
    if isinstance(value, Mapping):
        return StabilityInfo.model_validate(dict(value))
    raise ValueError(
        "record_stability_info must be a boolean, mapping, or StabilityInfo"
    )


def stability_request_is_active(value: StabilityRequest) -> bool:
    """Return True if the request asks for any capture or modifier field."""
    parsed = parse_stability_request(value)
    if parsed is None:
        return False
    if parsed is True:
        return True
    return (
        any(getattr(parsed, field) is True for field in STABILITY_FIELDS)
        or bool(parsed.routed_experts_start_len)
        or parsed.sampling_probabilities_mode is not None
    )


def serialize_stability_request(
    value: StabilityRequest,
) -> bool | dict[str, bool | int | str | None]:
    """Wire representation for /api/v1/asample."""
    parsed = parse_stability_request(value)
    if parsed is None:
        return False
    if parsed is True:
        return True
    return parsed.model_dump(exclude_none=True)


def _resolve_probabilities_mode(
    *,
    explicit_mode: SamplingProbabilitiesMode | None,
    policy_mode: RecipeSamplingProbabilitiesMode,
    policy_mask_top_k: int | None,
    sampling_params: Mapping[str, Any] | None,
    supports_head_tail: bool,
) -> SamplingProbabilitiesMode:
    if (
        policy_mode != "auto"
        and explicit_mode is not None
        and explicit_mode != policy_mode
    ):
        raise ValueError(
            f"sampling_probabilities_mode={explicit_mode!r} is not allowed by this "
            f"deployment (pinned to {policy_mode!r})"
        )
    requested_mode: RecipeSamplingProbabilitiesMode = (
        explicit_mode if explicit_mode is not None else policy_mode
    )

    if requested_mode == "top_k":
        if not supports_head_tail:
            raise ValueError(
                "sampling_probabilities_mode='top_k' is not supported on Megatron "
                "or speculative pools. Use 'support' with greedy sampling or bounded top_k."
            )
        if sampling_params is not None:
            is_filtered, _, _, _ = sampling_filter_state(sampling_params)
            if is_filtered:
                raise ValueError(
                    "sampling_probabilities_mode='top_k' requires unfiltered sampling "
                    "(temperature >= 1e-6, top_k == -1, top_p == 1.0, min_p == 0); "
                    "use bounded top_k with sampling_probabilities_mode='support' "
                    "for filtered sampling"
                )
        return "top_k"

    if requested_mode == "support":
        if sampling_params is not None:
            _, _, top_k_int, has_bounded_support = sampling_filter_state(
                sampling_params
            )
            if policy_mask_top_k is None and not has_bounded_support:
                raise ValueError(
                    "sampling_probabilities_mode='support' requires greedy sampling "
                    f"or bounded top_k (1..{MAX_SAMPLING_MASK_SUPPORT_TOKENS})"
                )
            if (
                policy_mask_top_k is not None
                and top_k_int is not None
                and top_k_int > MAX_SAMPLING_MASK_SUPPORT_TOKENS
            ):
                raise ValueError(
                    "sampling_probabilities_mode='support' requires greedy sampling "
                    f"or bounded top_k (1..{MAX_SAMPLING_MASK_SUPPORT_TOKENS})"
                )
        return "support"

    # requested_mode == "auto": use support when sampling_params are unavailable,
    # when the backend does not support head+tail, or when a legacy recipe sets
    # sampling_mask_top_k; otherwise top_k for unfiltered and support for bounded filtered.
    if sampling_params is None:
        return "support"
    is_filtered, _, top_k_int, has_bounded_support = sampling_filter_state(
        sampling_params
    )
    if policy_mask_top_k is not None:
        if top_k_int is not None and top_k_int > MAX_SAMPLING_MASK_SUPPORT_TOKENS:
            raise ValueError(
                "sampling_probabilities_mode='support' requires greedy sampling "
                f"or bounded top_k (1..{MAX_SAMPLING_MASK_SUPPORT_TOKENS})"
            )
        return "support"
    if not supports_head_tail:
        if not has_bounded_support:
            raise ValueError(
                "Exact probability capture ('support') on Megatron or speculative pools "
                "requires greedy sampling or bounded top_k "
                f"(1..{MAX_SAMPLING_MASK_SUPPORT_TOKENS})"
            )
        return "support"
    if not is_filtered:
        return "top_k"
    if not has_bounded_support:
        raise ValueError(
            "filtered sampling with sampling_probabilities capture requires greedy "
            f"sampling or bounded top_k (1..{MAX_SAMPLING_MASK_SUPPORT_TOKENS}); "
            "unfiltered sampling (top_k == -1, top_p == 1.0) uses head+tail top_k capture"
        )
    return "support"


def resolve_capture_plan(
    request: StabilityRequest,
    recipe_config: Mapping[str, Any] | RecipeStabilityConfig | None = None,
    *,
    sampling_params: Mapping[str, Any] | None = None,
    supports_head_tail: bool = True,
) -> CapturePlan | None:
    """Resolve a client's record_stability_info against the deployment's policy."""
    parsed = parse_stability_request(request)
    if parsed is None:
        return None
    policy = (
        recipe_config
        if isinstance(recipe_config, RecipeStabilityConfig)
        else RecipeStabilityConfig.model_validate(dict(recipe_config or {}))
    )
    explicit_mode: SamplingProbabilitiesMode | None = None
    if parsed is True:
        start_len = 0
        resolved = {
            field: getattr(policy, field) == "default" for field in STABILITY_FIELDS
        }
        if not any(resolved.values()):
            allowed = [
                field
                for field in STABILITY_FIELDS
                if getattr(policy, field) == "allowed"
            ]
            if allowed:
                raise ValueError(
                    "record_stability_info=True has no default stability fields enabled "
                    "on this deployment; request specific fields via StabilityInfo(...) "
                    f"(allowed: {', '.join(allowed)})"
                )
            raise ValueError("stability info capture is disabled on this deployment")
    else:
        resolved = {}
        for field in STABILITY_FIELDS:
            client_choice = getattr(parsed, field)
            if getattr(policy, field) == "off" and client_choice is True:
                raise ValueError(
                    f"stability info capture for {field!r} is disabled by this deployment"
                )
            resolved[field] = client_choice is True

        if resolved["sampling_probabilities"] and parsed.sampling_mask is False:
            raise ValueError("sampling_probabilities requires sampling_mask")

        explicit_mode = parsed.sampling_probabilities_mode
        if explicit_mode is not None and not resolved["sampling_probabilities"]:
            if policy.sampling_probabilities == "off":
                raise ValueError(
                    "stability info capture for 'sampling_probabilities' is disabled by this deployment"
                )
            raise ValueError(
                "sampling_probabilities_mode requires sampling_probabilities capture"
            )

        start_len = parsed.routed_experts_start_len or 0
        if start_len > 0 and not resolved["routed_experts"]:
            if policy.routed_experts == "off":
                raise ValueError(
                    "stability info capture for 'routed_experts' is disabled by this deployment"
                )
            raise ValueError("routed_experts_start_len requires routed_experts capture")

    if resolved["sampling_probabilities"]:
        resolved["sampling_mask"] = True
        prob_mode = _resolve_probabilities_mode(
            explicit_mode=explicit_mode,
            policy_mode=policy.sampling_probabilities_mode,
            policy_mask_top_k=policy.sampling_mask_top_k,
            sampling_params=sampling_params,
            supports_head_tail=supports_head_tail,
        )
    else:
        prob_mode = "support"

    plan = CapturePlan(
        routed_experts=resolved["routed_experts"],
        routed_experts_start_len=start_len if resolved["routed_experts"] else 0,
        sampling_mask=resolved["sampling_mask"],
        sampling_probabilities=resolved["sampling_probabilities"],
        sampling_probabilities_mode=prob_mode,
        sampling_mask_top_k=(
            policy.sampling_mask_top_k
            if resolved["sampling_mask"] and prob_mode != "top_k"
            else None
        ),
        ttl_seconds=policy.ttl_seconds,
    )
    return plan if plan.any_enabled else None
