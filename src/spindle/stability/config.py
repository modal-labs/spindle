"""Stability info request types, recipe policy, and capture plan resolution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

StabilityFieldPolicy = Literal["off", "allowed", "default"]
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


class StabilityInfo(BaseModel):
    """Per-field client request for server-side stability info capture.

    Omitted or None fields are not captured; recipe 'default' policies apply
    only to bare record_stability_info=True.
    """

    model_config = ConfigDict(extra="forbid")

    routed_experts: bool | None = None
    sampling_mask: bool | None = None
    sampling_probabilities: bool | None = None


class RecipeStabilityConfig(BaseModel):
    """Deployment recipe settings controlling which stability fields may be captured."""

    model_config = ConfigDict(extra="forbid")

    routed_experts: StabilityFieldPolicy = "off"
    sampling_mask: StabilityFieldPolicy = "off"
    sampling_probabilities: StabilityFieldPolicy = "off"
    sampling_mask_top_k: int | None = Field(default=None, ge=1)
    ttl_seconds: int = Field(default=DEFAULT_CAPTURE_TTL_SECONDS, ge=1)

    @model_validator(mode="after")
    def _validate_policy_consistency(self) -> RecipeStabilityConfig:
        if self.sampling_probabilities != "off" and self.sampling_mask == "off":
            raise ValueError(
                "stability_info.sampling_probabilities requires "
                "sampling_mask to be 'allowed' or 'default'"
            )
        return self


class CapturePlan(BaseModel):
    """Resolved server-side capture flags for one sampling request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    routed_experts: bool = False
    sampling_mask: bool = False
    sampling_probabilities: bool = False
    sampling_mask_top_k: int | None = None
    ttl_seconds: int = Field(default=DEFAULT_CAPTURE_TTL_SECONDS, ge=1)

    @property
    def any_enabled(self) -> bool:
        return self.routed_experts or self.sampling_mask or self.sampling_probabilities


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
    """Return True if the request enables any stability capture field."""
    parsed = parse_stability_request(value)
    if parsed is None:
        return False
    if parsed is True:
        return True
    return any(getattr(parsed, field) is True for field in STABILITY_FIELDS)


def serialize_stability_request(
    value: StabilityRequest,
) -> bool | dict[str, bool | None]:
    """Wire representation for /api/v1/asample."""
    parsed = parse_stability_request(value)
    if parsed is None:
        return False
    if parsed is True:
        return True
    return parsed.model_dump(exclude_none=True)


def resolve_capture_plan(
    request: StabilityRequest,
    recipe_config: Mapping[str, Any] | RecipeStabilityConfig | None = None,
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
    if parsed is True:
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

    if resolved["sampling_probabilities"]:
        resolved["sampling_mask"] = True

    plan = CapturePlan(
        routed_experts=resolved["routed_experts"],
        sampling_mask=resolved["sampling_mask"],
        sampling_probabilities=resolved["sampling_probabilities"],
        sampling_mask_top_k=(
            policy.sampling_mask_top_k if resolved["sampling_mask"] else None
        ),
        ttl_seconds=policy.ttl_seconds,
    )
    return plan if plan.any_enabled else None
