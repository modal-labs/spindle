"""Python deployment configs: the recipe plus backend settings used to deploy it."""

from __future__ import annotations

import hashlib
import json
import math
import re
import runpy
import sys
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from spindle import __version__
from spindle.backends.deployment import (
    resolve_backend_settings,
    resolve_draft_asset_path,
)
from spindle.backends.loom_config import resolve_loom_checkpoint
from spindle.configuration import BaseConfig
from spindle.inference.parallelism import SGLangParallelism
from spindle.inference.serving import LORA_PLUGIN
from spindle.stability import RecipeStabilityConfig

# Modal's smallest ephemeral disk request.
MIN_EPHEMERAL_DISK_MIB = 524_288
MAX_APP_NAME_LENGTH = 63


def lora_run_id(frontend: str, definition_id: str) -> str:
    return f"{frontend}-lora-{definition_id}"


def _jsonable(value):
    return json.loads(json.dumps(value))


def _asset_path(recipe: BaseConfig) -> str:
    repo = recipe.model_weights or recipe.model
    # A pinned snapshot must not share a directory with recipes tracking the same repo's default branch.
    if recipe.backend == "loom":
        return f"/assets/.loom/{repo}/{recipe.weights_revision}"
    return f"/assets/{repo}"


def _validate_recipe(recipe: BaseConfig) -> None:
    defaults = {
        key: value
        for key, value in vars(BaseConfig).items()
        if not key.startswith("_") and not callable(value)
    }
    unknown = sorted(set(vars(recipe)) - set(defaults))
    if unknown:
        raise ValueError(f"unknown config settings: {', '.join(unknown)}")
    for field, default in defaults.items():
        if field not in vars(recipe):
            continue
        value = getattr(recipe, field)
        if field in {"trainer_gpu", "inference_gpu"}:
            valid = isinstance(value, str) or (
                isinstance(value, (list, tuple))
                and bool(value)
                and all(isinstance(gpu, str) for gpu in value)
            )
            if not valid:
                raise ValueError(
                    f"{field} must be a string or non-empty array of strings"
                )
        elif field in {
            "inference_target_concurrency",
            "inference_scaleup_window_s",
            "image_token_id",
        }:
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{field} must be a positive integer or None")
        elif isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{field} must be boolean")
        elif isinstance(default, int):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{field} must be integer")
        elif isinstance(default, float):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{field} must be number")
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValueError(f"{field} must be string")
        elif isinstance(default, dict):
            if not isinstance(value, dict):
                raise ValueError(f"{field} must be object")


class DeploymentConfig(BaseModel):
    """Recipe plus the backend settings used to deploy one model."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    recipe: BaseConfig
    trainer_settings: dict
    inference_settings: dict
    # Configs saved before versioning have no version and report 0.1.0.
    spindle_version: str = "0.1.0"
    # Renewed on every forced trainer redeploy so trainers on the old app drain.
    trainer_refresh: str | None = Field(default=None, exclude_if=lambda v: v is None)
    # Unset on rows from releases whose frontend chose the data-parallel rank.
    sampler_handles_affinity: bool = Field(default=False, exclude_if=lambda v: not v)
    # Unset on LoRA rows from releases whose inference app deploys no Stitch 0.1 pools.
    stitch_lora_pool: bool = Field(default=False, exclude_if=lambda v: not v)

    @field_validator("recipe", mode="before")
    @classmethod
    def restore_recipe(cls, value):
        return BaseConfig(**value) if isinstance(value, dict) else value

    @field_serializer("recipe")
    def serialize_recipe(self, recipe: BaseConfig) -> dict[str, object]:
        # Registry retries compare the raw recipe with deployments from earlier releases.
        fields = vars(recipe).copy()
        if recipe.backend != "loom" and not recipe.loom_cfg:
            fields.pop("loom_cfg")
        return fields

    @classmethod
    def from_registry(cls, row: object) -> DeploymentConfig:
        """Load a stored config, ignoring fields a newer Spindle wrote."""
        if not isinstance(row, dict):
            raise TypeError(f"expected a config object, got {type(row).__name__}")
        return cls.model_validate(
            {k: v for k, v in row.items() if k in cls.model_fields}
        )

    @classmethod
    def create(cls, recipe: BaseConfig) -> DeploymentConfig:
        """Copy the recipe and attach backend settings."""
        _validate_recipe(recipe)
        pinned = BaseConfig(**_jsonable(vars(recipe)))
        if pinned.backend == "loom":
            _, pinned.weights_revision = resolve_loom_checkpoint(pinned)
            pinned.inference_image = pinned.inference_image or "sglang-v0.5.23-6ce41f3"
        RecipeStabilityConfig.model_validate(pinned.stability_info)
        for field in ("trainer_disk_mib", "inference_disk_mib"):
            disk = getattr(pinned, field)
            if disk and disk < MIN_EPHEMERAL_DISK_MIB:
                raise ValueError(
                    f"{field} must be 0 or at least {MIN_EPHEMERAL_DISK_MIB}"
                )
        routing = pinned.inference_lora_routing
        if routing not in {None, "affinity", "cache_wait"}:
            raise ValueError(f"unknown inference_lora_routing: {routing}")
        prefill_rate = pinned.inference_routing_prefill_tokens_per_second
        if prefill_rate is not None and not (
            isinstance(prefill_rate, (int, float))
            and math.isfinite(prefill_rate)
            and prefill_rate > 0
        ):
            raise ValueError(
                "inference_routing_prefill_tokens_per_second must be positive"
            )
        trainer_settings, inference_settings = resolve_backend_settings(
            pinned, _asset_path(pinned)
        )
        deployment = cls(
            recipe=pinned,
            trainer_settings=_jsonable(trainer_settings),
            inference_settings=_jsonable(inference_settings),
            spindle_version=__version__,
        )
        deployment.sampler_handles_affinity = deployment.sampler_ranks > 1
        deployment.stitch_lora_pool = pinned.parameterization == "lora"
        if deployment.stitch_lora_pool:
            _validate_lora_sampler(deployment)
        recipe = deployment.recipe
        if routing is None:
            routing = "cache_wait" if recipe.parameterization == "lora" else "affinity"
            recipe.inference_lora_routing = routing
        if routing == "cache_wait":
            if recipe.inference_routing_balance_absolute is None:
                running = deployment.inference_settings["max_running_requests"]
                recipe.inference_routing_balance_absolute = max(4, round(0.4 * running))
            _validate_cache_wait(deployment)
        return deployment

    @property
    def name(self) -> str:
        return self.recipe.name

    @property
    def model(self) -> str:
        return self.recipe.model

    @property
    def parameterization(self) -> str:
        return self.recipe.parameterization

    @property
    def max_context_length(self) -> int:
        return self.recipe.max_context_length

    @property
    def image_token_id(self) -> int | None:
        return self.recipe.image_token_id

    @property
    def definition_id(self) -> str:
        return self.recipe.name

    @property
    def trainer_app_name(self) -> str:
        return f"{self.recipe.platform['frontend']}-trainer-{self.recipe.name}"

    @property
    def inference_app_name(self) -> str:
        return f"{self.recipe.platform['frontend']}-inference-{self.recipe.name}"

    def check_app_names(self) -> None:
        names = [self.trainer_app_name, self.inference_app_name]
        if self.stitch_lora_pool:
            run_id = lora_run_id(str(self.recipe.platform["frontend"]), self.name)
            names.append(f"stitch-{run_id}")
        for name in names:
            if len(name) > MAX_APP_NAME_LENGTH:
                raise ValueError(
                    f"name too long: app {name!r} would exceed "
                    f"{MAX_APP_NAME_LENGTH} characters"
                )

    @property
    def weights_repo(self) -> str:
        return self.recipe.model_weights or self.recipe.model

    @property
    def asset_path(self) -> str:
        return _asset_path(self.recipe)

    @property
    def draft_asset_path(self) -> str | None:
        return resolve_draft_asset_path(self.recipe)

    @property
    def sampler_layout(self) -> SGLangParallelism:
        return SGLangParallelism.from_options(self.inference_settings)

    @property
    def sampler_ranks(self) -> int:
        return self.sampler_layout.ranks

    def trainer_identity(self) -> tuple:
        recipe = self.recipe
        identity = (
            recipe.name,
            recipe.model,
            recipe.model_weights,
            recipe.weights_revision,
            recipe.parameterization,
            recipe.max_context_length,
            recipe.backend,
            recipe.miles_cfg,
            recipe.megatron_cfg,
            recipe.checkpoint_persistence_concurrency,
            recipe.sampler_persistence_concurrency,
            recipe.trainer_gpu,
            recipe.trainer_gpus_per_node,
            recipe.trainer_nodes,
            recipe.trainer_rdma,
            recipe.trainer_cpu,
            recipe.trainer_memory_mib,
            recipe.trainer_disk_mib,
            recipe.trainer_max_clients_per_instance,
            recipe.trainer_max_clients_per_batch,
            recipe.trainer_timeout_s,
            recipe.trainer_env,
            recipe.trainer_image,
            recipe.stability_info,
            self.trainer_settings,
            self.spindle_version,
        )
        if self.trainer_refresh is None:
            return identity
        return (*identity, self.trainer_refresh)

    def trainer_revision(self) -> str:
        payload = json.dumps(self.trainer_identity(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def inference_identity(self) -> tuple:
        recipe = self.recipe
        return (
            recipe.name,
            recipe.model,
            recipe.model_weights,
            recipe.weights_revision,
            recipe.inference_draft_model,
            recipe.inference_draft_model_revision,
            recipe.parameterization,
            recipe.max_context_length,
            recipe.sglang_cfg,
            recipe.inference_image,
            recipe.inference_gpu,
            recipe.inference_gpus_per_node,
            recipe.inference_rdma,
            recipe.inference_cpu,
            recipe.inference_memory_mib,
            recipe.inference_disk_mib,
            recipe.inference_min_replicas,
            recipe.inference_max_replicas,
            recipe.inference_target_concurrency,
            recipe.inference_scaleup_window_s,
            recipe.inference_scaledown_window_s,
            recipe.inference_startup_timeout_s,
            recipe.inference_env,
            # cache_wait pools publish routing observations; others do not.
            recipe.inference_lora_routing,
            recipe.stability_info,
            self.inference_settings,
            self.spindle_version,
            self.sampler_handles_affinity,
            self.stitch_lora_pool,
        )


def _validate_lora_sampler(deployment: DeploymentConfig) -> None:
    """Reject settings that the LoRA server inside SGLang cannot honor."""
    recipe = deployment.recipe
    if recipe.inference_rdma:
        raise ValueError("inference_rdma is not supported for LoRA samplers")
    if deployment.inference_settings.get("tokenizer_worker_num", 1) > 1:
        raise ValueError(
            "LoRA samplers support one SGLang tokenizer worker, so leave "
            "sglang_cfg.tokenizer_worker_num unset"
        )
    # SGLang loads every plugin when the variable is empty.
    allowed = recipe.inference_env.get("SGLANG_PLUGINS")
    if allowed and LORA_PLUGIN not in {name.strip() for name in allowed.split(",")}:
        raise ValueError(
            f"inference_env sets SGLANG_PLUGINS={allowed!r}, which turns off "
            f"Spindle's LoRA server. Add {LORA_PLUGIN!r} to the list or unset it."
        )


def _validate_cache_wait(deployment: DeploymentConfig) -> None:
    """Reject settings the router would refuse on every sample."""
    recipe = deployment.recipe
    if deployment.sampler_ranks != 1:
        raise ValueError(
            "inference_lora_routing='cache_wait' requires one SGLang data-parallel "
            f"rank, but this sampler runs {deployment.sampler_ranks}. SGLang "
            "publishes no routing observations under data parallelism, so set "
            "it to 'affinity'."
        )
    relative = recipe.inference_routing_balance_relative
    if (
        not (isinstance(relative, (int, float)) and math.isfinite(relative))
        or relative < 1
    ):
        raise ValueError("inference_routing_balance_relative must be finite and >= 1")
    absolute = recipe.inference_routing_balance_absolute
    if not isinstance(absolute, int) or isinstance(absolute, bool) or absolute < 0:
        raise ValueError(
            "inference_routing_balance_absolute must be a non-negative integer"
        )
    threshold = recipe.inference_routing_cache_threshold
    if not (isinstance(threshold, (int, float)) and 0 <= threshold <= 1):
        raise ValueError("inference_routing_cache_threshold must be between 0 and 1")


def config_path(name: str) -> Path:
    """Locate an installed example config without maintaining a model catalog."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("invalid config name")
    return Path(
        str(files("spindle").joinpath("configs", name.replace("-", "_") + ".py"))
    )


def load(path: str | Path) -> BaseConfig:
    """Execute a Python config file and read its exported config object."""
    path = Path(path).resolve()
    if path.suffix != ".py":
        raise ValueError("deployment configs must be Python .py files")
    original_path = sys.path[:]
    sys.path.insert(0, str(path.parent))
    try:
        namespace = runpy.run_path(str(path))
        config = namespace.get("config")
        if not isinstance(config, BaseConfig):
            raise ValueError(f"{path} must export a BaseConfig instance named config")
        return config
    finally:
        sys.path[:] = original_path


def validate_frontend(recipes: list[BaseConfig]) -> None:
    if not recipes:
        raise ValueError("at least one deployment is required")
    if len({recipe.name for recipe in recipes}) != len(recipes):
        raise ValueError("duplicate deployment name")
    first = recipes[0]
    for recipe in recipes:
        if recipe.platform != first.platform:
            raise ValueError("deployments on one frontend must share platform settings")
        if (
            recipe.session_idle_timeout_s != first.session_idle_timeout_s
            or recipe.pool_idle_timeout_s != first.pool_idle_timeout_s
            or recipe.sweep_interval_s != first.sweep_interval_s
        ):
            raise ValueError(
                "deployments on one frontend must share lifecycle settings"
            )
