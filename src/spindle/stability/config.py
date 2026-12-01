"""Stability info request types, recipe policy, and capture plan resolution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


def _validate_start_len(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("routed_experts_start_len must be a non-negative integer")
    return value


class StabilityInfo(BaseModel):
    """Per-field client request for server-side stability info capture.

    None follows the deployment recipe default; True requires capture; False skips it.
    """

    model_config = ConfigDict(extra="forbid")

    routed_experts: bool | None = None
    routed_experts_start_len: int | None = None
    sampling_mask: bool | None = None
    sampling_probabilities: bool | None = None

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
    sampling_mask_top_k: int | None = Field(default=None, ge=1)
    ttl_seconds: int = Field(default=DEFAULT_CAPTURE_TTL_SECONDS, ge=1)

    @model_validator(mode="after")
    def _validate_policy_consistency(self) -> RecipeStabilityConfig:
        if self.sampling_probabilities == "default" and self.sampling_mask == "off":
            raise ValueError(
                "stability_info.sampling_probabilities='default' requires "
                "sampling_mask to be 'allowed' or 'default'"
            )
        return self


class CapturePlan(BaseModel):
    """Resolved server-side capture flags for one sampling request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    routed_experts: bool = False
    routed_experts_start_len: int = Field(default=0, ge=0)
    sampling_mask: bool = False
    sampling_probabilities: bool = False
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
        """Serialize for internal task/sidecar wire payloads, omitting default 0 start_len."""
        exclude = (
            {"routed_experts_start_len"} if self.routed_experts_start_len == 0 else None
        )
        return self.model_dump(mode="json", exclude=exclude)


StabilityRequest = bool | Mapping[str, Any] | StabilityInfo | None


def parse_stability_request(value: StabilityRequest) -> StabilityInfo | None:
    """Normalize duck-typed record_stability_info to StabilityInfo, or None if off."""
    if value is None or value is False:
        return None
    if value is True:
        return StabilityInfo()
    if isinstance(value, StabilityInfo):
        return value.model_copy()
    if isinstance(value, Mapping):
        return StabilityInfo.model_validate(dict(value))
    raise ValueError(
        "record_stability_info must be a boolean, mapping, or StabilityInfo"
    )


def serialize_stability_request(
    value: StabilityRequest,
) -> bool | dict[str, bool | int | None]:
    """Wire representation for /api/v1/asample."""
    parsed = parse_stability_request(value)
    if parsed is None:
        return False
    dumped = parsed.model_dump(exclude_none=True)
    return dumped or True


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
    resolved: dict[str, bool] = {}
    for field in STABILITY_FIELDS:
        client_choice = getattr(parsed, field)
        recipe_choice = getattr(policy, field)
        if recipe_choice == "off":
            if client_choice is True:
                raise ValueError(
                    f"stability info capture for {field!r} is disabled by this deployment"
                )
            resolved[field] = False
        elif recipe_choice == "allowed":
            resolved[field] = client_choice is True
        else:
            resolved[field] = client_choice is not False

    if resolved["sampling_probabilities"]:
        if parsed.sampling_mask is False:
            raise ValueError("sampling_probabilities requires sampling_mask")
        if policy.sampling_mask == "off":
            raise ValueError(
                "stability info capture for 'sampling_mask' is disabled by this deployment"
            )
        resolved["sampling_mask"] = True

    start_len = parsed.routed_experts_start_len or 0
    if start_len > 0 and not resolved["routed_experts"]:
        if policy.routed_experts == "off":
            raise ValueError(
                "stability info capture for 'routed_experts' is disabled by this deployment"
            )
        raise ValueError("routed_experts_start_len requires routed_experts capture")

    plan = CapturePlan(
        routed_experts=resolved["routed_experts"],
        routed_experts_start_len=start_len if resolved["routed_experts"] else 0,
        sampling_mask=resolved["sampling_mask"],
        sampling_probabilities=resolved["sampling_probabilities"],
        sampling_mask_top_k=(
            policy.sampling_mask_top_k if resolved["sampling_mask"] else None
        ),
        ttl_seconds=policy.ttl_seconds,
    )
    return plan if plan.any_enabled else None
