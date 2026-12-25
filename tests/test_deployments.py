import argparse
import asyncio
import time
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from tinker.types import SupportedModel

from spindle.backends.deployment import backend_config, serving_options
from spindle.backends.megatron_config import parse_backend_config
from spindle.backends.miles_config import MilesBackendConfig, lora_target_flags
from spindle.backends.miles_arguments import (
    apply_config_overrides,
    defer_config_overrides,
)
from spindle.configs.qwen35_9b_lora_16k import Config as Parent
from spindle.configuration import BaseConfig
from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.control_plane.deployments import (
    DeploymentConflict,
    DeploymentRequest,
    CLAIM_TIMEOUT_S,
    REGISTRY_CLAIM_PREFIX,
    VERSION_CHECK_S,
    DeploymentNotFound,
    DeploymentRoutes,
    RegistryUnavailable,
    mark_registry_changed,
)
from spindle.control_plane.keys import model_key, placement_key
from spindle.control_plane.records import ModelRecord
from spindle.deployments import (
    DeploymentConfig,
    config_path,
    load,
    validate_frontend,
)
from spindle.providers.local import InMemoryKeyValueStore
from spindle.providers.modal.deployment_apps import deployment_env


def recipe(preset="qwen35-9b-lora-16k", **changes):
    data = vars(load(config_path(preset)))
    for path, value in changes.items():
        keys = path.split("__")
        target = data
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return BaseConfig(**data)


def resolved(spec=None, **changes):
    return DeploymentConfig.create(spec or recipe(**changes))


class CountingStore(InMemoryKeyValueStore):
    """An in-memory registry that counts full reads and single-file lookups."""

    def __init__(self, values=None):
        super().__init__(values)
        self.reads = 0
        self.gets = 0

    async def list_keys(self, prefix):
        self.reads += 1
        return await super().list_keys(prefix)

    async def get(self, key):
        self.gets += 1
        return await super().get(key)


def routes_for(*deployments):
    kv = CountingStore({d.name: d.model_dump(mode="json") for d in deployments})
    versions = InMemoryKeyValueStore()
    return DeploymentRoutes(lambda: kv, lambda: versions), kv


async def register_elsewhere(routes, store, deployment):
    """What `spindle deploy` or another frontend container does: write, then mark."""
    await store.put(deployment.name, deployment.model_dump(mode="json"))
    await mark_registry_changed(routes.versions())


@pytest.mark.parametrize("preset", ["qwen35-9b-lora-16k", "qwen35-4b-fft-64k"])
def test_sampler_metrics_are_enabled_by_default_and_can_be_disabled(preset):
    assert resolved(recipe(preset)).inference_settings["enable_metrics"] is True
    disabled = resolved(recipe(preset, sglang_cfg__enable_metrics=False))
    assert disabled.inference_settings["enable_metrics"] is False


def test_multi_node_lora_captures_land_on_the_checkpoint_volume():
    assert "capture_dir" not in backend_config(recipe())
    multi_node = backend_config(recipe("qwen38-27b-lora-256k"))
    assert multi_node["capture_dir"] == "/checkpoints/.spindle-captures"
    dsv41 = backend_config(recipe("deepseek-v41-flash-lora-8k"))
    assert dsv41["capture_dir"] == "/checkpoints/.spindle-captures"


def test_presets_context_topology_and_backend_options():
    spec = recipe()
    config = backend_config(spec)["miles"]
    assert (
        config["actor_num_gpus_per_node"],
        config["tensor_model_parallel_size"],
        config["max_lora_slots"],
    ) == (4, 4, 6)
    assert config["cli_options"]["recompute_num_layers"] == 1
    assert config["extra_args"] == ("--seq-length", "16384")
    large = recipe("qwen35-9b-lora-64k")
    assert large.max_context_length == 65536
    assert backend_config(large)["miles"]["actor_num_gpus_per_node"] == 8
    fft = backend_config(recipe("qwen35-4b-fft-64k"))["megatron"]
    assert fft["provider_overrides"]["recompute_granularity"] == "full"


def test_no_model_catalog_required():
    spec = recipe(
        model="my-org/new-model",
        miles_cfg__model_type="",
        miles_cfg__cli_options={
            "num_layers": 12,
            "hidden_size": 768,
            "num_attention_heads": 12,
        },
    )
    assert resolved(spec).model == "my-org/new-model"
    assert backend_config(spec)["miles"]["model_type"] == ""


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"miles_cfg__cli_options": {"hf_checkpoint": "other"}}, "managed"),
        (
            {"miles_cfg__cli_options": {"pipeline_model_parallel_size": 2}},
            "managed",
        ),
        ({"sglang_cfg": {"model_path": "other"}}, "managed"),
        ({"sglang_cfg": {"tp_size": 2}}, "replica GPU"),
        ({"trainer_max_clients_per_instance": 7}, "max_lora_slots"),
        ({"miles_cfg__cli_options__lora_type": "canonical_lora"}, "managed"),
        ({"trainer_max_clients_per_batch": 0}, "trainer_max_clients_per_batch"),
        (
            {
                "miles_cfg__lora_type": "lora",
                "miles_cfg__target_modules": ["q_proj", "in_proj_qkv", "in_proj_z"],
            },
            "list all of in_proj_qkv, in_proj_z, in_proj_b, in_proj_a",
        ),
        (
            {
                "miles_cfg__lora_type": "lora",
                "miles_cfg__target_modules": [
                    "*.in_proj_qkv",
                    "in_proj_z",
                    "in_proj_b",
                    "in_proj_a",
                ],
            },
            "by name",
        ),
    ],
)
def test_invalid_integrations_fail_when_building_backend_settings(changes, match):
    spec = recipe(**changes)
    with pytest.raises(ValueError, match=match):
        backend_config(spec)
        serving_options(spec)


def test_canonical_gdn_targets_do_not_require_fused_gate_adapters():
    spec = recipe(miles_cfg__target_modules=["q_proj", "in_proj_qkv", "in_proj_z"])
    definition = DeploymentConfig.create(spec)
    assert definition.inference_settings["lora_target_modules"] == [
        "q_proj",
        "in_proj_qkvz",
    ]


def test_deepseek_v41_lora_recipe():
    row = resolved(recipe("deepseek-v41-flash-lora-8k"))
    miles = MilesBackendConfig(**row.trainer_settings["miles"])
    assert (
        miles.world_size,
        miles.tensor_model_parallel_size,
        miles.context_parallel_size,
        miles.expert_model_parallel_size,
        miles.expert_tensor_parallel_size,
    ) == (16, 1, 1, 16, 1)
    arguments = miles.miles_arguments()
    assert arguments[arguments.index("--megatron-to-hf-mode") + 1] == "raw"
    assert arguments[arguments.index("--max-tokens-per-gpu") + 1] == "8192"
    assert miles.cli_options["moe_router_freeze_gate"] is True
    assert lora_target_flags(miles.target_modules) == (True, True, False)

    serving = row.inference_settings
    assert serving["enable_lora"] is True
    assert serving["max_lora_rank"] == 32
    assert serving["lora_target_modules"] == [
        "attn.wq_a",
        "attn.wkv",
        "attn.wq_b",
        "attn.wo_b",
        "ffn.shared_experts.w1",
        "ffn.shared_experts.w2",
        "ffn.shared_experts.w3",
    ]
    assert serving["disable_shared_experts_fusion"] is True
    assert row.recipe.inference_env["SGLANG_DSV4_FP4_DEQUANT"] == "1"
    assert serving["weight_loader_disable_mmap"] is False
    assert row.recipe.trainer_image == "miles-v0.1.2-99e1ebe"
    assert row.model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert row.asset_path == "/assets/deepseek-ai/DeepSeek-V4.1-Flash"
    assert json.loads(serving["json_model_override_args"])["vision_n_layers"] == 0


@pytest.mark.parametrize(
    "name, tp",
    [("deepseek-v41-flash-lora-32k", 4), ("deepseek-v41-flash-lora-32k-b300", 2)],
)
def test_deepseek_v41_lora_32k_recipes_keep_tensor_parallelism(name, tp):
    row = resolved(recipe(name))
    miles = MilesBackendConfig(**row.trainer_settings["miles"])
    assert (miles.tensor_model_parallel_size, miles.expert_model_parallel_size) == (
        tp,
        16,
    )
    assert row.inference_settings["context_length"] == 32768


@pytest.mark.parametrize(
    "name",
    [
        "deepseek-v41-flash-lora-64k",
        "deepseek-v41-flash-1017-lora-64k",
        "deepseek-v41-flash-1214-lora-64k",
    ],
)
def test_deepseek_v41_long_context_recipes_train_one_row_per_micro_batch(name):
    miles = MilesBackendConfig(**resolved(recipe(name)).trainer_settings["miles"])
    arguments = miles.miles_arguments()
    assert arguments[arguments.index("--micro-batch-size") + 1] == "1"
    assert miles.cli_options["qkv_format"] == "bshd"


def test_deepseek_v41_128k_packs_thd_with_allgather_cp():
    row = resolved(recipe("deepseek-v41-flash-lora-128k"))
    miles = MilesBackendConfig(**row.trainer_settings["miles"])
    assert miles.context_parallel_size == 2
    assert miles.max_tokens_per_gpu == 65536
    assert miles.dynamic_batch_size is True
    assert miles.cli_options["allgather_cp"] is True
    assert miles.cli_options["qkv_format"] == "thd"
    assert row.recipe.inference_lora_routing == "affinity"
    assert row.recipe.inference_target_concurrency == 64
    assert row.recipe.inference_env["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"] == "0"
    assert row.recipe.inference_env["SGLANG_DSV4_FP4_DEQUANT"] == "0"
    sglang = row.inference_settings
    assert (
        sglang["tp_size"]
        == sglang["ep_size"]
        == row.recipe.inference_gpus_per_node
        == 4
    )
    assert sglang["mem_fraction_static"] == 0.85
    assert sglang["speculative_algorithm"] is None
    assert sglang["speculative_dspark_block_size"] is None


@pytest.mark.parametrize("context, tp", [("8k", 1), ("32k", 4), ("64k", 8)])
def test_deepseek_v41_1017_recipes_load_the_1017_release(context, tp):
    row = resolved(recipe(f"deepseek-v41-flash-1017-lora-{context}"))
    miles = MilesBackendConfig(**row.trainer_settings["miles"])
    assert miles.tensor_model_parallel_size == tp
    assert row.asset_path == "/assets/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert row.recipe.weights_revision == "1bae0e1088993b9b82de08f59de5be5a34e42170"


@pytest.mark.parametrize("name", ["kimi-k3-lora-32k", "ergo-lora-256k"])
def test_shared_expert_recipes_keep_routed_experts_and_unembedding_frozen(
    name: str,
) -> None:
    miles = MilesBackendConfig(**resolved(recipe(name)).trainer_settings["miles"])
    assert lora_target_flags(miles.target_modules) == (True, True, False)
    assert not any(".experts." in target for target in miles.target_modules)


def test_asset_paths_follow_the_model():
    a = resolved()
    assert a.asset_path == f"/assets/{a.recipe.model}"
    b = resolved(recipe(model="other/Qwen3.5-9B-Base"))
    assert a.asset_path != b.asset_path


@pytest.mark.parametrize(
    "field",
    ["inference_target_concurrency", "inference_scaleup_window_s", "image_token_id"],
)
@pytest.mark.parametrize("value", [0, "32", True])
def test_settings_that_are_positive_integers_or_none(field, value):
    assert resolved(**{field: 48})
    with pytest.raises(ValueError, match=field):
        resolved(**{field: value})


@pytest.mark.parametrize("field", ["trainer_disk_mib", "inference_disk_mib"])
def test_disk_requests_below_modal_minimum_are_rejected(field):
    with pytest.raises(ValueError, match=field):
        resolved(**{field: 100_000})


def test_model_weights_override_assets_but_not_the_served_model():
    row = resolved(recipe(model_weights="org/model-bf16"))
    assert row.model == row.recipe.model
    assert row.weights_repo == "org/model-bf16"
    assert row.asset_path == "/assets/org/model-bf16"
    assert row.trainer_settings["miles"]["hf_checkpoint"] == row.asset_path
    assert row.trainer_identity() != resolved().trainer_identity()
    assert row.inference_identity() != resolved().inference_identity()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (dict(inference_lora_routing="nearest"), "unknown inference_lora_routing"),
        (
            dict(inference_routing_prefill_tokens_per_second=0),
            "prefill_tokens_per_second",
        ),
        *(
            (dict(inference_lora_routing="cache_wait", **change), match)
            for change, match in [
                (dict(inference_routing_balance_relative=0.5), "balance_relative"),
                (dict(inference_routing_balance_absolute=-1), "balance_absolute"),
                (dict(inference_routing_cache_threshold=1.5), "cache_threshold"),
            ]
        ),
    ],
)
def test_invalid_routing_fails_at_deploy(changes, match):
    with pytest.raises(ValueError, match=match):
        resolved(**changes)


@pytest.mark.parametrize(
    ("preset", "changes", "routing"),
    [
        ("qwen35-9b-lora-16k", {}, "cache_wait"),
        ("qwen35-4b-fft-64k", {}, "affinity"),
        ("qwen35-9b-lora-16k", dict(inference_lora_routing="affinity"), "affinity"),
    ],
)
def test_lora_pools_with_one_data_parallel_rank_default_to_cache_wait(
    preset, changes, routing
):
    row = resolved(recipe(preset, **changes))
    assert row.recipe.inference_lora_routing == routing


@pytest.mark.parametrize(
    ("options", "tp", "ranks", "running"),
    [
        ({}, 4, 1, 32),
        ({"dp_size": 2}, 2, 2, 32),
        ({"tp_size": 2, "dp_size": 2}, 2, 2, 32),
        ({"attn_dp_size": 4}, 4, 4, 128),
        ({"dwdp_size": 4}, 4, 4, 128),
        ({"ep_size": 2, "moe_dp_size": 2, "attn_cp_size": 2}, 4, 1, 32),
        ({"dp_size": 4, "enable_dp_attention": True}, 4, 4, 128),
        ({"attn_dp_size": 4, "max_running_requests": 48}, 4, 4, 48),
    ],
)
def test_sampler_layout_sets_tp_capacity_and_ranks(
    options: dict, tp: int, ranks: int, running: int
) -> None:
    deployment = resolved(
        recipe("qwen35-4b-fft-64k", inference_gpus_per_node=4, sglang_cfg=options)
    )
    assert deployment.inference_settings["tp_size"] == tp
    assert deployment.inference_settings["max_running_requests"] == running
    assert deployment.sampler_ranks == ranks


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"tp_size": 4, "dp_size": 2}, "requires 8 GPUs"),
        ({"tp_size": 2}, "requires 2 GPUs"),
        ({"dp_size": 3}, "dp_size=3 must divide the replica GPU allocation of 4"),
        ({"dp_size": 0}, "dp_size must be a positive integer"),
        (
            {"max_running_requests": None},
            "max_running_requests must be a positive integer",
        ),
        (
            {"max_running_requests": False},
            "max_running_requests must be a positive integer",
        ),
        ({"attn_cp_size": True}, "attn_cp_size must be a positive integer"),
        ({"dp_size": 2}, "dynamic LoRA loading"),
        ({"dwdp_size": 4}, "requires pinned adapters"),
        ({"dwdp_size": 2}, "dwdp_size must equal tp_size"),
        ({"dwdp_size": 2, "dp_size": 2}, "cannot combine"),
        ({"moe_dp_size": 3}, "moe_dp_size"),
        ({"moe_dp_size": 2}, "moe_dp_size must equal attn_cp_size"),
        ({"moe_dp_size": 2, "attn_cp_size": 2, "ep_size": 4}, "ep_size .* moe_dp_size"),
        ({"attn_dp_size": 4, "lora_backend": "triton"}, "requires pinned adapters"),
        ({"dp_size": 4, "enable_dp_attention": True}, "requires pinned adapters"),
        ({"tp_size": None}, "tp_size must be a positive integer"),
        ({"attn_dp_size": True}, "attn_dp_size must be a positive integer"),
        ({"ep_size": 2.0}, "ep_size must be a positive integer"),
        ({"ep_size": 3}, "ep_size must divide tp_size"),
        ({"enable_dp_attention": "true"}, "enable_dp_attention must be true or false"),
        ({"attn_dp_size": 3}, "attn_dp_size must divide tp_size"),
        ({"dp_size": 8, "enable_dp_attention": True}, "attn_dp_size must divide"),
        ({"tp_size": 2, "dp_size": 2, "attn_dp_size": 2}, "cannot combine"),
        ({"attn_dp_size": 4, "attn_cp_size": 2}, "attn_cp_size"),
    ],
)
def test_invalid_sampler_layout_fails_at_deploy(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolved(inference_gpus_per_node=4, sglang_cfg=options)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"inference_rdma": True}, "inference_rdma is not supported"),
        ({"sglang_cfg": {"tokenizer_worker_num": 2}}, "one SGLang tokenizer worker"),
        ({"inference_env": {"SGLANG_PLUGINS": "other"}}, "turns off Spindle's LoRA"),
        ({"inference_env": {"SGLANG_PLUGINS": " , "}}, "turns off Spindle's LoRA"),
        ({"inference_env": {"SGLANG_PLUGINS": "other, spindle"}}, None),
        ({"inference_env": {"SGLANG_PLUGINS": ""}}, None),
        ({"sglang_cfg": {"tokenizer_worker_num": 1}}, None),
    ],
)
def test_settings_the_lora_server_cannot_honor_fail_at_deploy(
    fields: dict, message: str | None
) -> None:
    if message is None:
        assert resolved(**fields).stitch_lora_pool
    else:
        with pytest.raises(ValueError, match=message):
            resolved(**fields)
    # Full-weight samplers do not run it.
    resolved(recipe("qwen35-4b-fft-64k", **fields))


@pytest.mark.parametrize(
    "options", [{"attn_dp_size": 4}, {"dp_size": 4, "enable_dp_attention": True}]
)
def test_each_attention_rank_needs_a_request_slot(options: dict) -> None:
    spec = recipe(
        "qwen35-4b-fft-64k",
        inference_gpus_per_node=4,
        sglang_cfg={**options, "max_running_requests": 2},
    )
    with pytest.raises(ValueError, match="max_running_requests must be at least 4"):
        resolved(spec)


def test_cache_wait_requires_one_scheduler():
    with pytest.raises(ValueError, match="publishes no routing observations"):
        resolved(recipe("qwen35-35b-a3b-fft-64k", inference_lora_routing="cache_wait"))


def test_zero_replica_gpus_cannot_infer_a_tensor_group():
    with pytest.raises(
        ValueError, match="inference_gpus_per_node must be a positive integer"
    ):
        resolved(inference_gpus_per_node=0, sglang_cfg={})


@pytest.mark.parametrize(
    ("running", "absolute"), [(4, 4), (32, 13), (80, 32), (128, 51)]
)
def test_cache_wait_balance_scales_with_running_requests(running, absolute):
    row = resolved(sglang_cfg__max_running_requests=running)
    assert row.recipe.inference_routing_balance_absolute == absolute
    assert row.recipe.inference_routing_prefill_tokens_per_second is None
    configured = resolved(
        sglang_cfg__max_running_requests=running, inference_routing_balance_absolute=7
    )
    assert configured.recipe.inference_routing_balance_absolute == 7


def test_switching_routing_redeploys_the_pool():
    # Only cache_wait pools run the observer.
    affinity = resolved(inference_lora_routing="affinity")
    assert affinity.inference_identity() != resolved().inference_identity()


def test_trainer_image_is_part_of_trainer_identity():
    trainer = resolved(recipe(trainer_image="trainer-x"))
    assert trainer.trainer_identity() != resolved().trainer_identity()
    assert trainer.inference_identity() == resolved().inference_identity()


@pytest.mark.anyio
async def test_routing_prefers_longest_context():
    small = resolved(recipe("deepseek-v41-flash-lora-8k"))
    large = resolved(recipe("deepseek-v41-flash-lora-32k"))
    routes, _ = routes_for(small, large)
    assert (await routes.select(small.model, "lora")).definition_id == large.name
    assert (await routes.select(small.name)).definition_id == small.name
    assert (await routes.capabilities())[0] == SupportedModel(
        model_name=small.model,
        max_context_length=32768,
        trainable=True,
        sampleable=True,
    )
    validate_frontend([small.recipe, large.recipe])

    twin = resolved(recipe("deepseek-v41-flash-lora-8k", name="twin"))
    routes, _ = routes_for(small, twin)
    assert (await routes.select(small.model, "lora")).definition_id == small.name

    other = resolved(recipe(name="other", model="org/other"))
    routes, _ = routes_for(other)
    assert (await routes.select(other.model, "lora")).definition_id == other.name


@pytest.mark.anyio
async def test_sampling_prefers_longest_context_and_training_filters_parameterization():
    lora = resolved()
    fft = resolved(recipe("qwen35-4b-fft-64k", model=lora.model))
    for deployments in ((lora, fft), (fft, lora)):
        routes, _ = routes_for(*deployments)
        assert (await routes.select(lora.model)).name == fft.name
        assert (await routes.select(lora.model, "lora")).name == lora.name
        assert (await routes.select(lora.model, "full")).name == fft.name
        assert (await routes.select(deployments[1].name)).name == deployments[1].name
        assert await routes.select("missing") is None
        assert await routes.select(lora.name, "full") is None


def test_native_false_list_aliases_and_scalar_overrides():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-feature", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--tp", "--tensor-parallel-size", dest="tp_size", type=int)
    parser.add_argument("--unchanged")
    argv = ["--use-feature", "--layers", "1", "2", "--tp=4", "--unchanged", "keep"]
    apply_config_overrides(
        parser, {"use_feature": False, "layers": [3], "tp_size": 8}, argv
    )
    parsed = parser.parse_args(argv)
    assert vars(parsed) == {
        "use_feature": False,
        "layers": [3],
        "tp_size": 8,
        "unchanged": "keep",
    }
    with pytest.raises(ValueError, match="unknown backend option"):
        apply_config_overrides(parser, {"typo": 1}, [])
    with pytest.raises(ValueError, match="boolean"):
        apply_config_overrides(parser, {"use_feature": "false"}, [])
    with pytest.raises(ValueError, match="list"):
        apply_config_overrides(parser, {"layers": "1,2"}, [])


def test_deferred_overrides_see_arguments_added_after_hook():
    parser = argparse.ArgumentParser()
    argv = ["--qkv-format", "bshd"]
    defer_config_overrides(parser, {"qkv_format": "thd", "fused": False}, argv)
    parser.add_argument("--qkv-format")
    parser.add_argument("--fused", action="store_true")
    assert vars(parser.parse_args(argv)) == {"qkv_format": "thd", "fused": False}
    assert vars(parser.parse_args(argv)) == {"qkv_format": "thd", "fused": False}
    assert argv == ["--qkv-format", "bshd", "--qkv-format=thd"]


@pytest.mark.anyio
async def test_multiple_models_same_http_service_and_old_binding_survives_switch():
    store = InMemoryKeyValueStore()
    plane = ControlPlane(store, SimpleNamespace())
    first = resolved()
    other = resolved(recipe(name="other", model="org/other-model"))
    app = create_control_plane_app(plane, [first, other], api_key="test")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://one-frontend",
        headers={"x-api-key": "test"},
    ) as client:
        session = (await client.post("/api/v1/create_session", json={})).json()[
            "session_id"
        ]
        for seq, row in enumerate([first, other]):
            response = await client.post(
                "/api/v1/create_model",
                json={
                    "session_id": session,
                    "model_seq_id": seq,
                    "base_model": row.model,
                    "lora_config": {"rank": 32},
                },
            )
            assert response.status_code == 200, response.text
            record = await store.get(model_key(response.json()["model_id"]))
            assert record["engine_definition_id"] == row.definition_id
        configs = await client.get("/api/v1/spindle/deployments")
        assert len(configs.json()["deployments"]) == 2
        client.headers.clear()
        assert (await client.get("/api/v1/spindle/deployments")).status_code == 401


async def names(routes):
    return [d.name for d in await routes.definitions()]


@pytest.mark.anyio
async def test_the_registry_is_reread_only_after_it_changes():
    base = resolved()
    routes, store = routes_for(base)
    await routes.definitions()
    before = store.reads
    assert (await routes.select(base.model)).name == base.name
    assert (await routes.select(base.name)).name == base.name
    assert await routes.select("Unknown/Model") is None
    assert store.reads == before
    other = resolved(recipe("qwen3-8b-lora-32k"))
    await register_elsewhere(routes, store, other)
    found = await asyncio.gather(*(routes.select(other.model) for _ in range(10)))
    assert {d.name for d in found} == {other.name}
    assert store.reads == before + 1  # one read for the change, shared


@pytest.mark.anyio
async def test_version_checks_are_shared_and_at_most_once_a_second():
    base = resolved()
    routes, _ = routes_for(base)
    await routes.definitions()
    checks = []
    get = routes.versions().get

    async def counted(key):
        checks.append(key)
        return await get(key)

    routes.versions().get = counted
    await asyncio.gather(*(routes.select(base.model) for _ in range(20)))
    assert checks == []
    routes._checked_at -= VERSION_CHECK_S
    await asyncio.gather(*(routes.select(base.model) for _ in range(20)))
    assert len(checks) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("retried", ["add", "remove"])
async def test_a_retried_write_repairs_a_lost_version_update(retried):
    base = resolved()
    writer, store = routes_for(base)
    reader = DeploymentRoutes(writer.kv, writer.versions)
    variant = await writer.build(DeploymentRequest(name="variant", base=base.name))
    if retried == "remove":
        await writer.add(variant)
    await reader.definitions()
    # The first attempt's registry write landed but its version update was lost.
    if retried == "add":
        await store.put("variant", variant.model_dump(mode="json"))
        await writer.add(variant)
    else:
        await store.delete("variant")
        with pytest.raises(DeploymentNotFound):
            await writer.remove("variant")
    reader._checked_at -= VERSION_CHECK_S
    assert (await reader.get("variant") is not None) == (retried == "add")


@pytest.mark.anyio
@pytest.mark.parametrize("failing", ["version", "registry"])
async def test_a_failed_read_serves_hits_but_never_answers_not_found(failing):
    base = resolved()
    routes, store = routes_for(base)
    await routes.definitions()
    added = resolved(recipe(name="added"))
    await register_elsewhere(routes, store, added)

    async def unavailable(*args):
        raise ConnectionError("unavailable")

    if failing == "version":
        routes.versions().get = unavailable
    else:
        store.list_keys = unavailable
    routes._checked_at -= VERSION_CHECK_S
    attempts = store.reads
    for _ in range(10):  # cached hits keep working, and the read backs off
        assert (await routes.select(base.model)).name == base.name
    assert store.reads <= attempts + 1
    with pytest.raises(RegistryUnavailable):
        await routes.get(added.name)
    async with client_for(routes) as client:
        listed = await client.get("/api/v1/spindle/deployments")
    assert (listed.status_code, listed.json()["error"]) == (503, "registry_unavailable")


@pytest.mark.anyio
async def test_unreadable_registry_files_are_skipped_and_kept():
    base = resolved()
    routes, store = routes_for(base)
    await store.put("invalid", {"recipe": {"name": "invalid"}})
    await store.put("not-json", {})
    read = store.get

    async def get(key):
        if key == "not-json":
            raise json.JSONDecodeError("truncated", "{", 1)
        return await read(key)

    store.get = get
    assert await names(routes) == [base.name]
    assert await read("invalid") is not None
    assert await read("not-json") is not None


@pytest.mark.anyio
async def test_the_registry_ignores_fields_a_newer_spindle_wrote():
    base = resolved()
    routes, store = routes_for(base)
    row = {**base.model_dump(mode="json"), "added_in_a_later_release": True}
    await store.put(base.name, row)
    with pytest.raises(ValueError):
        DeploymentConfig.model_validate(row)
    assert await names(routes) == [base.name]


def client_for(routes, store=None, **hooks):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_control_plane_app(
                ControlPlane(store or InMemoryKeyValueStore(), SimpleNamespace()),
                routes,
                api_key="test",
                **hooks,
            )
        ),
        base_url="http://frontend",
        headers={"x-api-key": "test"},
    )


@pytest.mark.anyio
async def test_every_recipe_routes_by_name_and_plain_models_pick_the_longest():
    kv = InMemoryKeyValueStore()
    base = resolved()
    longer = resolved(recipe(name="longer", max_context_length=65536))
    routes, _ = routes_for(base, longer)
    assert (await routes.select(base.model)).definition_id == "longer"
    assert (await routes.select(base.name)).definition_id == base.definition_id
    assert await routes.capabilities() == [
        SupportedModel(
            model_name=base.model,
            max_context_length=65536,
            trainable=True,
            sampleable=True,
        ),
        SupportedModel(
            model_name="longer",
            max_context_length=65536,
            trainable=True,
            sampleable=True,
        ),
        SupportedModel(
            model_name=base.name,
            max_context_length=base.max_context_length,
            trainable=True,
            sampleable=True,
        ),
    ]
    async with client_for(routes, kv) as client:
        session_id = (await client.post("/api/v1/create_session", json={})).json()[
            "session_id"
        ]
        for seq, model_name, expected in (
            (0, base.model, "longer"),
            (1, base.name, base.definition_id),
        ):
            response = await client.post(
                "/api/v1/create_model",
                json={
                    "session_id": session_id,
                    "model_seq_id": seq,
                    "base_model": model_name,
                    "lora_config": {"rank": 32},
                },
            )
            assert response.status_code == 200, response.text
            row = await kv.get(model_key(response.json()["model_id"]))
            assert row["engine_definition_id"] == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    "preset,rejected,message,accepted",
    [
        (
            "qwen35-9b-lora-16k",
            ({"rank": 8, "train_mlp": False}, {"rank": 8, "train_unembed": False}),
            "train_mlp=True",
            {},
        ),
        (
            "gpt-oss-20b-lora-32k-loom",
            ({"rank": 33},),
            "rank must be between 1 and 32",
            {},
        ),
        (
            "inkling2-small-lora-128k-loom",
            ({"rank": 8, "train_mlp": True},),
            "train_mlp=False",
            {"train_mlp": False},
        ),
        (
            "deepseek-v41-flash-1214-lora-128k-loom",
            ({"rank": 8, "train_unembed": True},),
            "train_unembed=False",
            {"train_unembed": False},
        ),
    ],
)
async def test_create_model_rejects_untrainable_lora_before_a_trainer_starts(
    preset: str,
    rejected: tuple[dict[str, int | bool], ...],
    message: str,
    accepted: dict[str, bool],
) -> None:
    kv = InMemoryKeyValueStore()
    definition = resolved(recipe(preset))
    routes, _ = routes_for(definition)
    async with client_for(routes, kv) as client:
        session_id = (await client.post("/api/v1/create_session", json={})).json()[
            "session_id"
        ]
        for seq, lora_config in enumerate(rejected):
            response = await client.post(
                "/api/v1/create_model",
                json={
                    "session_id": session_id,
                    "model_seq_id": seq,
                    "base_model": definition.model,
                    "lora_config": lora_config,
                },
            )
            assert response.status_code == 400, response.text
            assert message in response.json()["message"]
        assert not await kv.list_items("trainer_demand:")
        response = await client.post(
            "/api/v1/create_model",
            json={
                "session_id": session_id,
                "model_seq_id": len(rejected),
                "base_model": definition.model,
                "lora_config": {"rank": 8, "seed": 7, **accepted},
            },
        )
        assert response.status_code == 200, response.text


@pytest.mark.anyio
async def test_queues_report_each_recipe():
    async def list_instances():
        return ()

    plane = ControlPlane(
        InMemoryKeyValueStore(), SimpleNamespace(list_instances=list_instances)
    )
    spec = recipe(trainer_max_instances=3, trainer_max_clients_per_instance=4)
    app = create_control_plane_app(plane, [resolved(spec)], api_key="test")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://frontend",
        headers={"x-api-key": "test"},
    ) as client:
        response = await client.get("/api/v1/spindle/queues")
        assert response.status_code == 200, response.text
        [queue] = response.json()["queues"]
        assert queue["name"] == spec.name
        assert queue["backlog"] == {"count": 0, "oldest_age_s": None}
        assert queue["slots"] == {"used": 0, "free": 0, "per_trainer": 4}
        assert queue["trainers"] == {"running": 0, "starting": 0, "max": 3}
        assert queue["recent"] == {
            "window_s": 3600.0,
            "added": 0,
            "placed": 0,
            "released": 0,
            "wait_s": {"p50": None, "p95": None, "max": None},
        }


def test_native_boolean_opposite_flags_and_optional_value():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bias", dest="bias", action="store_true")
    parser.add_argument("--no-bias", dest="bias", action="store_false")
    parser.add_argument("--optional", nargs="?")
    parser.add_argument("--keep", action="store_true")
    argv = ["--bias", "--optional", "--keep"]
    apply_config_overrides(parser, {"bias": False, "optional": "supplied"}, argv)
    assert vars(parser.parse_args(argv)) == {
        "bias": False,
        "optional": "supplied",
        "keep": True,
    }
    parser.add_argument("--custom", action="append")
    with pytest.raises(ValueError, match="unsupported argparse action"):
        apply_config_overrides(parser, {"custom": [1]}, [])


def test_native_type_callbacks_receive_text():
    def readable_int(value):
        return int(value.strip().removesuffix("k")) * (
            1000 if value.endswith("k") else 1
        )

    parser = argparse.ArgumentParser()
    parser.add_argument("--context-length", type=readable_int)
    parser.add_argument("--sizes", nargs="+", type=readable_int)
    argv = []
    apply_config_overrides(parser, {"context_length": 65536, "sizes": [32, "2k"]}, argv)
    args = parser.parse_args(argv)
    assert args.context_length == 65536
    assert args.sizes == [32, 2000]


def test_native_sections_survive_serialization_without_allowlist():
    spec = recipe("qwen35-4b-fft-64k")
    data = vars(spec)
    data["megatron_cfg"]["provider_overrides"]["future_provider_option"] = {
        "layers": [1, 4],
        "enabled": False,
    }
    data["megatron_cfg"]["optimizer_overrides"] = {"future_optimizer_option": 0.125}
    data["megatron_cfg"]["distributed_overrides"] = {"future_ddp_option": False}
    spec = BaseConfig(**data)
    settings = backend_config(spec, "/assets/pinned")
    config, _ = parse_backend_config(json.loads(json.dumps(settings)))
    assert config.hf_checkpoint == "/assets/pinned"
    assert config.seq_length == spec.max_context_length
    assert config.provider_overrides["future_provider_option"] == {
        "layers": [1, 4],
        "enabled": False,
    }
    assert config.optimizer_overrides == {"future_optimizer_option": 0.125}
    assert config.distributed_overrides == {"future_ddp_option": False}
    assert config.optimizer.lr == 0.0001
    assert vars(spec) == data  # Building does not consume or mutate the config.


@pytest.mark.parametrize(
    "section,options,match",
    [
        ("provider_overrides", {"context_parallel_size": 4}, "managed"),
        ("optimizer_overrides", {"bf16": False}, "managed"),
        ("distributed_overrides", {"use_distributed_optimizer": False}, "managed"),
        ("provider_overrides", [], "mapping"),
        ("optimizer", {"optimizer": "sgd"}, "Adam"),
    ],
)
def test_megatron_cli_options_preserve_integration_contract(section, options, match):
    spec = recipe("qwen35-4b-fft-64k", **{f"megatron_cfg__{section}": options})
    with pytest.raises(ValueError, match=match):
        backend_config(spec)


@pytest.mark.parametrize(
    "changes, match",
    [
        (
            {"miles_cfg__megatron_to_hf_mode": "raw", "miles_cfg__lora_type": "lora"},
            "canonical_lora",
        ),
        (
            {
                "miles_cfg__megatron_to_hf_mode": "bridge",
                "miles_cfg__lora_type": "canonical_lora",
            },
            "requires megatron_to_hf_mode raw",
        ),
    ],
)
@pytest.mark.parametrize(
    "image", ["miles-v0.2.0-8c5de26", "miles-v0.2.0-e814245", "miles-v0.2.0-9e5c16c"]
)
def test_miles_v020_rejects_untested_trainer_layouts(changes, match, image):
    with pytest.raises(ValueError, match=match):
        backend_config(recipe(trainer_image=image, **changes))


@pytest.mark.parametrize(
    "image", ["miles-v0.2.0-8c5de26", "miles-v0.2.0-e814245", "miles-v0.2.0-9e5c16c"]
)
@pytest.mark.parametrize("mode,layout", [("raw", "canonical_lora"), ("bridge", "lora")])
def test_miles_v020_accepts_supported_adapter_layouts(image, mode, layout):
    backend_config(
        recipe(
            trainer_image=image,
            miles_cfg__megatron_to_hf_mode=mode,
            miles_cfg__lora_type=layout,
        )
    )


@pytest.mark.parametrize("image", ["", "miles-v0.1.2-99e1ebe"])
def test_canonical_slots_require_the_native_capable_image(image):
    with pytest.raises(ValueError, match="canonical_lora requires trainer_image"):
        backend_config(
            recipe(trainer_image=image, miles_cfg__lora_type="canonical_lora")
        )


@pytest.mark.parametrize(
    "changes,match",
    [
        (
            {"trainer_image": "miles-v0.2.0-c0bec74-inkling2-mini-attn"},
            "TP=CP=expert-TP=1",
        ),
        ({"miles_cfg__model_type": "inkling2"}, "model_type inkling2-mini"),
        (
            {"miles_cfg__tensor_model_parallel_size": 2, "trainer_gpus_per_node": 8},
            "TP=expert-TP=1",
        ),
        ({"trainer_nodes": 2}, "single-node"),
    ],
)
def test_mini_context_image_keeps_unsupported_topologies_out(changes, match):
    with pytest.raises(ValueError, match=match):
        backend_config(recipe("inkling2-mini-lora-128k", **changes))


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"miles_cfg__model_type": "kimi-k3"}, "ergo model_type"),
        (
            {
                "miles_cfg__expert_model_parallel_size": 8,
                "miles_cfg__expert_tensor_parallel_size": 2,
            },
            "CP=expert-TP=1",
        ),
        ({"miles_cfg__context_parallel_size": 2}, "CP=expert-TP=1"),
        (
            {
                "trainer_gpus_per_node": 16,
                "trainer_nodes": 2,
                "miles_cfg__tensor_model_parallel_size": 16,
            },
            "KV heads",
        ),
    ],
)
def test_ergo_image_keeps_unsupported_topologies_out(changes: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        backend_config(recipe("ergo-lora-256k", **changes))


def test_backend_dispatch_rejects_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        backend_config(recipe(backend="missing"))


def test_new_miles_and_sglang_options_need_no_deployment_schema_change():
    spec = recipe(
        miles_cfg__cli_options__future_miles_option=[1, 2],
        sglang_cfg__future_sglang_option=False,
    )
    assert backend_config(spec)["miles"]["cli_options"]["future_miles_option"] == [
        1,
        2,
    ]
    assert serving_options(spec)["future_sglang_option"] is False


def test_fft_capacity_is_checked_by_backend_setup():
    with pytest.raises(ValueError, match="FFT trainers admit one client"):
        backend_config(recipe("qwen35-4b-fft-64k", trainer_max_clients_per_instance=2))


def test_reserved_environment_is_checked_by_modal_setup():
    with pytest.raises(ValueError, match="managed"):
        deployment_env({"SPINDLE_BACKEND_CONFIG": "oops"})
    assert deployment_env({"MY_SETTING": "value"}) == {"MY_SETTING": "value"}


def test_record_creation_copies_without_reparsing():
    spec = recipe()
    original = vars(spec)
    row = DeploymentConfig.create(spec)
    assert vars(spec) == original
    assert row.asset_path == f"/assets/{spec.model}"
    row.recipe.miles_cfg["max_lora_rank"] = 64
    assert spec.miles_cfg["max_lora_rank"] == 32
    saved = row.model_dump_json()
    assert DeploymentConfig.model_validate_json(saved).model_dump(
        mode="json"
    ) == row.model_dump(mode="json")


def test_python_config_composition(tmp_path):
    path = tmp_path / "model.py"
    path.write_text(
        "from spindle.configs.qwen35_9b_lora_16k import Config as Parent\n"
        "class Config(Parent):\n"
        "    name = 'custom'\n"
        "    overrides = {'trainer_memory_mib': 123456}\n"
        "config = Config()\n"
    )
    custom = load(path)
    original = recipe()
    assert custom.name == "custom"
    assert custom.trainer_memory_mib == 123456
    assert custom.miles_cfg == original.miles_cfg
    assert original.trainer_memory_mib == 65536
    custom.trainer_max_instances = 9
    assert custom.trainer_max_instances == 9
    assert original.trainer_max_instances == 1


def test_worker_record_contains_resolved_settings(monkeypatch):
    record = resolved()
    assert record.trainer_settings["miles"]["actor_num_gpus_per_node"] == 4
    assert record.inference_settings["max_lora_rank"] == 32
    assert DeploymentConfig.model_validate_json(record.model_dump_json()).model_dump(
        mode="json"
    ) == record.model_dump(mode="json")


@pytest.mark.parametrize("source", ["Config = {}", "class Config: pass", "value = 1"])
def test_config_file_must_export_config_subclass(tmp_path, source):
    path = tmp_path / "model.py"
    path.write_text(source)
    with pytest.raises(ValueError, match="BaseConfig instance"):
        load(path)


def test_config_import_error_preserves_traceback_and_restores_path(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("raise RuntimeError('bad user config')")
    before = list(sys.path)
    with pytest.raises(RuntimeError, match="bad user config"):
        load(path)
    assert sys.path == before


def test_no_yaml_config_ingestion(tmp_path):
    with pytest.raises(ValueError, match=r"Python \.py"):
        load(tmp_path / "old.yaml")


def test_recipe_app_names_follow_the_recipe_name():
    base = resolved()
    assert base.trainer_app_name == f"spindle-trainer-{base.name}"
    assert base.inference_app_name == f"spindle-inference-{base.name}"
    named = resolved(recipe(platform__frontend="my-spindle"))
    assert named.trainer_app_name == f"my-spindle-trainer-{base.name}"
    assert named.inference_app_name == f"my-spindle-inference-{base.name}"

    inference = resolved(recipe(sglang_cfg__max_running_requests=24))
    assert inference.trainer_app_name == base.trainer_app_name
    assert inference.trainer_identity() == base.trainer_identity()
    assert inference.inference_identity() != base.inference_identity()

    trainer = resolved(recipe(miles_cfg__max_tokens_per_gpu=8192))
    assert trainer.trainer_app_name == base.trainer_app_name
    assert trainer.trainer_identity() != base.trainer_identity()
    assert trainer.inference_identity() == base.inference_identity()

    other = resolved(recipe("qwen35-9b-lora-64k"))
    assert other.trainer_app_name != base.trainer_app_name
    assert other.inference_app_name != base.inference_app_name
    assert "implementation" not in other.model_dump()


def test_examples_only_contain_model_infrastructure():
    for path in Path(config_path("qwen35-9b-lora-16k")).parent.glob("qwen*.py"):
        config = load(path)
        assert not hasattr(config, "deployment")
        assert not hasattr(config, "revision")


@pytest.mark.parametrize("value", ["invalid", 7])
def test_backend_parser_validates_configured_types_and_choices(value):
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=[1, 2], required=True)
    argv = ["--count", "1"]
    apply_config_overrides(parser, {"count": value}, argv)
    with pytest.raises(SystemExit):
        parser.parse_args(argv)


@pytest.mark.parametrize(
    "section,field",
    [
        ("optimizer_overrides", "lr"),
        ("optimizer_overrides", "adam_eps"),
        ("provider_overrides", "calculate_per_token_loss"),
        ("provider_overrides", "attention_backend"),
        ("distributed_overrides", "overlap_grad_reduce"),
    ],
)
def test_managed_backend_values_fail_before_record_creation(section, field):
    base = recipe("qwen35-4b-fft-64k")
    candidate = deepcopy(base)
    candidate.megatron_cfg[section] = {field: 1}
    with pytest.raises(ValueError, match=field):
        DeploymentConfig.create(candidate)


def test_multinode_ownership_and_topology():
    config = load(config_path("qwen38-27b-lora-256k"))
    row = DeploymentConfig.create(config)
    miles = row.trainer_settings["miles"]
    assert miles["actor_num_nodes"] == 2
    assert miles["actor_num_gpus_per_node"] == 8
    assert miles["tensor_model_parallel_size"] == 2
    assert miles["context_parallel_size"] == 8
    invalid = deepcopy(config)
    invalid.miles_cfg["actor_num_nodes"] = 3
    with pytest.raises(ValueError, match="actor_num_nodes"):
        DeploymentConfig.create(invalid)


def test_config_inheritance_and_constructor_overrides_copy_nested_options():
    class Child(Parent):
        name = "child"
        max_context_length = 8192
        overrides = {"miles_cfg.max_tokens_per_gpu": 8192}

    first, second = Child(), Child(name="second")
    first.miles_cfg["target_modules"].append("extra")
    first.miles_cfg["cli_options"]["recompute_num_layers"] = 2
    assert second.name == "second"
    assert second.max_context_length == 8192
    assert second.trainer_gpu == "H100"
    assert backend_config(second)["miles"]["max_tokens_per_gpu"] == 8192
    assert Parent().max_context_length == 16384
    for config in (second, Parent()):
        assert "extra" not in config.miles_cfg["target_modules"]
        assert config.miles_cfg["cli_options"]["recompute_num_layers"] == 1


def test_backend_dictionary_assignment_replaces_inherited_values():
    class Child(Parent):
        inference_gpu = "H100"
        sglang_cfg = {"max_running_requests": 4}

    config = Child()
    assert config.inference_gpu == "H100"
    assert config.inference_max_replicas == 8
    assert config.sglang_cfg == {"max_running_requests": 4}


def test_overrides_compose_across_generations_and_constructor():
    class Child(Parent):
        overrides = {
            "trainer_gpu": "H200",
            "trainer_env.FIRST": "1",
            "miles_cfg.max_tokens_per_gpu": 8192,
            "sglang_cfg.future_option.nested": [1, 2],
        }

    class Grandchild(Child):
        overrides = {
            "miles_cfg.max_tokens_per_gpu": 4096,
            "trainer_env.SECOND": "2",
        }

    config = Grandchild(
        name="custom",
        overrides={"miles_cfg.max_tokens_per_gpu": 2048},
    )
    assert config.name == "custom"
    assert config.trainer_gpu == "H200"
    assert config.trainer_env["FIRST"] == "1"
    assert config.trainer_env["SECOND"] == "2"
    assert config.miles_cfg["max_tokens_per_gpu"] == 2048
    assert Grandchild().miles_cfg["max_tokens_per_gpu"] == 4096
    assert Child().miles_cfg["max_tokens_per_gpu"] == 8192
    config.sglang_cfg["future_option"]["nested"].append(3)
    assert Child.overrides["sglang_cfg.future_option.nested"] == [1, 2]
    assert Grandchild().sglang_cfg["future_option"]["nested"] == [1, 2]
    assert "FIRST" not in Parent().trainer_env


def test_override_values_replace_dictionaries_and_lists():
    class Child(Parent):
        overrides = {"trainer_env": {"FIRST": "1"}}

    class Grandchild(Child):
        overrides = {
            "trainer_env": {},
            "miles_cfg.target_modules": ["q_proj"],
        }

    config = Grandchild()
    assert config.trainer_env == {}
    assert config.miles_cfg["target_modules"] == ["q_proj"]
    assert Child().trainer_env == {"FIRST": "1"}
    # Constructor fields replace the inherited section, then overrides apply.
    config = Grandchild(
        sglang_cfg={}, inference_gpu="H100", overrides={"inference_gpu": "H200"}
    )
    assert config.inference_gpu == "H200"
    assert config.sglang_cfg == {}


@pytest.mark.anyio
async def test_api_adds_take_a_base_or_a_recipe_under_frontend_settings():
    base = resolved()
    routes, store = routes_for(base)
    variant = await routes.build(
        DeploymentRequest(
            name="variant", base=base.name, overrides={"trainer_gpu": "H200"}
        )
    )
    assert variant.name == "variant" and variant.recipe.trainer_gpu == "H200"
    assert variant.model == base.model
    file_recipe = {**vars(recipe()), "platform": {"frontend": "elsewhere"}}
    from_file = await routes.build(
        DeploymentRequest(name="from-file", recipe=file_recipe)
    )
    assert from_file.recipe.platform == base.recipe.platform
    for name, overrides, kwargs, match in (
        ("x", {}, {"base": "missing"}, "unknown base"),
        ("x", {}, {"base": base.name, "recipe": {}}, "exactly one"),
        ("x", {"trainer_gpuu": "H200"}, {"base": base.name}, "trainer_gpuu"),
        ("x", {"platform.modal.region": "r"}, {"base": base.name}, "platform"),
        ("x", {"max_context_length": "big"}, {"base": base.name}, "integer"),
        ("x", {"sweep_interval_s": 1}, {"base": base.name}, "lifecycle"),
    ):
        with pytest.raises(ValueError, match=match):
            await routes.build(
                DeploymentRequest(name=name, overrides=overrides, **kwargs)
            )
    assert set(store._values) == {base.name}


@pytest.mark.parametrize(
    "body",
    [
        {"overrides": {"trainer_gpuu": "H200"}},
        {"overrides": {"platform": {}}},
        {"overrides": {"trainer_gpus_per_node": "2"}},
        {"overrides": {"trainer_gpu": 5}},
        {"overrides": {"trainer_disk_mib": 5}},
        {"base": "missing", "overrides": {}},
        {"base": None, "overrides": {}},
        {"name": "Bad Name", "overrides": {}},
        {"name": "a" * 50, "overrides": {}},
    ],
)
@pytest.mark.anyio
async def test_api_add_invalid_requests_fail_before_the_registry_write(body):
    base = resolved()
    routes, store = routes_for(base)
    request = {"name": "variant", "base": base.name, **body}
    if "base" in body and body["base"] is None:
        del request["base"]
    async with client_for(routes) as client:
        response = await client.post("/api/v1/spindle/deployments", json=request)
    assert response.status_code == 400, response.text
    assert "Traceback" not in response.json()["message"]
    assert set(store._values) == {base.name}


@pytest.mark.anyio
async def test_api_add_routes_at_once_conflicts_409_and_identical_adds_are_idempotent():
    base = resolved()
    routes, store = routes_for(base)
    async with client_for(routes) as client:

        async def post(name, overrides):
            return await client.post(
                "/api/v1/spindle/deployments",
                json={"name": name, "base": base.name, "overrides": overrides},
            )

        await routes.definitions()
        first = await post("variant", {"trainer_gpu": "H200"})
        assert first.status_code == 202, first.text
        # Listed straight away, without waiting for the cache to expire.
        assert "variant" in [d.name for d in await routes.definitions()]
        assert first.json()["deployment"]["name"] == "variant"
        assert first.json()["config"]["recipe"]["trainer_gpu"] == "H200"
        assert (await routes.get("variant")).recipe.trainer_gpu == "H200"
        identical = await post("variant", {"trainer_gpu": "H200"})
        conflict = await post("variant", {"trainer_gpu": "B200"})
        base_conflict = await post(base.name, {"trainer_gpu": "B200"})
        listed = (await client.get("/api/v1/spindle/deployments")).json()
    assert identical.status_code == 202
    assert conflict.status_code == base_conflict.status_code == 409
    assert conflict.json()["error"] == "conflict"
    assert "different settings" in conflict.json()["message"]
    assert sorted(d["name"] for d in listed["deployments"]) == [
        base.name,
        "variant",
    ]
    assert store._values["variant"]["recipe"]["trainer_gpu"] == "H200"
    with pytest.raises(DeploymentConflict):
        await routes.add(
            await routes.build(
                DeploymentRequest(
                    name="variant", base=base.name, overrides={"trainer_gpu": "B200"}
                )
            )
        )


@pytest.mark.anyio
async def test_api_remove_stops_routing_and_unknown_names_are_404():
    base = resolved()
    routes, store = routes_for(base)
    async with client_for(routes) as client:
        added = await client.post(
            "/api/v1/spindle/deployments",
            json={"name": "variant", "base": base.name, "overrides": {}},
        )
        assert added.status_code == 202, added.text
        assert await routes.get("variant") is not None
        removed = await client.delete("/api/v1/spindle/deployments/variant")
        assert removed.status_code == 200, removed.text
        assert removed.json()["deployment"]["name"] == "variant"
        listed = (await client.get("/api/v1/spindle/deployments")).json()
        assert [d["name"] for d in listed["deployments"]] == [base.name]
        assert "variant" not in store._values
        assert await routes.get("variant") is None
        missing = await client.delete("/api/v1/spindle/deployments/variant")
        assert missing.status_code == 404
        assert missing.json()["error"] == "not_found"


@pytest.mark.anyio
async def test_adding_a_config_starts_its_app_deploy_and_the_listing_tracks_it():
    base = resolved()
    routes, store = routes_for(base)
    deploying = set()

    async def deploy_apps(definition):
        deploying.add(definition.name)

    async def apps_status(definition):
        if definition.name == base.name:
            return {"apps": "deployed"}
        return {"apps": "deploying" if definition.name in deploying else "missing"}

    hooks = {"deploy_apps": deploy_apps, "apps_status": apps_status}
    async with client_for(routes, store, **hooks) as client:
        added = await client.post(
            "/api/v1/spindle/deployments",
            json={"name": "variant", "base": base.name, "overrides": {}},
        )
        assert added.status_code == 202, added.text
        assert added.json()["deployment"]["apps"] == "deploying"
        listed = (await client.get("/api/v1/spindle/deployments")).json()
    assert deploying == {"variant"}
    assert {d["name"]: d["apps"] for d in listed["deployments"]} == {
        base.name: "deployed",
        "variant": "deploying",
    }
    async with client_for(routes, store) as client:
        listed = (await client.get("/api/v1/spindle/deployments")).json()
    assert all("apps" not in d for d in listed["deployments"])


@pytest.mark.anyio
async def test_removing_a_config_stops_an_app_whose_deploy_finished_during_the_delete():
    base = resolved()
    routes, _ = routes_for(base)
    deployed, stopped = set(), []

    async def stop_apps(definition):
        if not deployed:  # the deploy worker's modal deploy returns right after this
            deployed.add(definition.trainer_app_name)
        else:
            stopped.extend(deployed)

    async with client_for(routes, stop_apps=stop_apps) as client:
        await client.post(
            "/api/v1/spindle/deployments",
            json={"name": "variant", "base": base.name, "overrides": {}},
        )
        variant = await routes.get("variant")
        removed = await client.delete("/api/v1/spindle/deployments/variant")
    assert removed.status_code == 200
    assert stopped == [variant.trainer_app_name]
    assert await routes.get("variant") is None


@pytest.mark.anyio
async def test_removing_a_config_models_still_train_on_needs_force_and_stops_its_apps():
    base = resolved()
    routes, _ = routes_for(base)
    plane = InMemoryKeyValueStore()
    stopped = set()

    async def stop_apps(definition):
        stopped.add(definition.name)

    model = ModelRecord(
        model_id="session:train:0",
        session_id="session",
        model_seq_id=0,
        engine_definition_id="variant",
        spec={},
        created_at=1.0,
    )
    await plane.put(model_key(model.model_id), model.model_dump())
    await plane.put(placement_key(model.model_id), {"model_id": model.model_id})
    async with client_for(routes, plane, stop_apps=stop_apps) as client:
        added = await client.post(
            "/api/v1/spindle/deployments",
            json={"name": "variant", "base": base.name, "overrides": {}},
        )
        assert added.status_code == 202, added.text
        refused = await client.delete("/api/v1/spindle/deployments/variant")
        assert refused.status_code == 409
        assert refused.json()["models"] == [
            {"model_id": model.model_id, "session_id": "session", "created_at": 1.0}
        ]
        assert stopped == set()
        assert await routes.get("variant") is not None
        forced = await client.delete("/api/v1/spindle/deployments/variant?force=true")
        assert forced.status_code == 200, forced.text
        # The orphaned model still names the config, but it is gone: 404, not 409.
        again = await client.delete("/api/v1/spindle/deployments/variant")
        assert again.status_code == 404
    assert stopped == {"variant"}
    assert await routes.get("variant") is None


@pytest.mark.anyio
async def test_re_adding_after_a_version_bump_is_no_conflict():
    base = resolved()
    routes, store = routes_for(base)
    request = DeploymentRequest(name="variant", base=base.name)
    first = await routes.add(await routes.build(request))
    first["recipe"].pop("loom_cfg", None)
    await store.put("variant", {**first, "spindle_version": "0.0.1"})
    await routes.add(await routes.build(request))
    assert (await store.get("variant"))["spindle_version"] == "0.0.1"


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.anyio
async def test_concurrent_first_adds_of_one_name_agree_on_a_winner(same):
    base = resolved()
    first, store = routes_for(base)
    second = DeploymentRoutes(first.kv, first.versions)
    overrides = {} if same else {"trainer_gpu": "B200"}
    requests = [
        DeploymentRequest(name="variant", base=base.name),
        DeploymentRequest(name="variant", base=base.name, overrides=overrides),
    ]
    configs = [await first.build(r) for r in requests]
    get, first_checks = store.get, asyncio.Barrier(2)
    checked = []

    async def get_after_both_checked(key):
        value = await get(key)
        checked.append(key)
        if len(checked) <= 2:
            await first_checks.wait()  # both adds find no config before either writes
        return value

    store.get = get_after_both_checked
    results = await asyncio.gather(
        first.add(configs[0]), second.add(configs[1]), return_exceptions=True
    )
    conflicts = [r for r in results if isinstance(r, DeploymentConflict)]
    assert len(conflicts) == (0 if same else 1)
    winner = configs[results.index(next(r for r in results if isinstance(r, dict)))]
    assert (await get("variant"))["recipe"] == winner.model_dump(mode="json")["recipe"]


@pytest.mark.anyio
async def test_a_claim_left_by_a_dead_container_expires():
    base = resolved()
    routes, store = routes_for(base)
    config = await routes.build(DeploymentRequest(name="variant", base=base.name))
    stale = time.time() - CLAIM_TIMEOUT_S - 1
    await routes.versions().put(
        REGISTRY_CLAIM_PREFIX + "variant", {"recipe": {"other": 1}, "at": stale}
    )
    await routes.add(config)
    assert await store.get("variant") is not None


async def listed_names(client):
    listed = (await client.get("/api/v1/spindle/deployments")).json()
    return {d["name"] for d in listed["deployments"]}


async def capability_names(client):
    body = (await client.get("/api/v1/get_server_capabilities")).json()
    return {row["model_name"] for row in body["supported_models"]}


@pytest.mark.parametrize("read", [listed_names, capability_names])
@pytest.mark.anyio
async def test_a_config_another_frontend_container_just_added_shows_at_once(read):
    base = resolved()
    writer, store = routes_for(base)
    reader = DeploymentRoutes(writer.kv, writer.versions)
    await reader.definitions()  # this container's cache predates the add
    other = resolved(recipe("qwen3-8b-lora-32k"))
    await writer.add(other)
    async with client_for(reader) as client:
        assert await read(client) & {other.name, other.model}


@pytest.mark.parametrize("algorithm", ["DFLASH", "NEXTN"])
def test_speculative_draft_model_is_downloaded_asset_and_sglang_path(algorithm):
    row = resolved(
        recipe(
            inference_draft_model="org/model-dflash",
            inference_draft_model_revision="draft-revision",
            sglang_cfg={"speculative_algorithm": algorithm},
        )
    )
    assert row.draft_asset_path.startswith("/assets/.drafts/org/model-dflash/")
    assert (
        row.inference_settings["speculative_draft_model_path"] == row.draft_asset_path
    )


def test_speculative_draft_model_cannot_replace_base_model():
    with pytest.raises(ValueError, match="different from the base model"):
        resolved(recipe(inference_draft_model="Qwen/Qwen3.5-9B-Base"))


def test_draft_revisions_have_separate_download_directories():
    def draft(revision):
        return resolved(
            recipe(
                inference_draft_model="org/draft",
                inference_draft_model_revision=revision,
            )
        )

    first, second = draft("revision-a"), draft("revision-b")
    assert first.asset_path == second.asset_path
    assert first.draft_asset_path != second.draft_asset_path
    assert first.draft_asset_path == draft("revision-a").draft_asset_path
    assert (
        first.inference_settings["speculative_draft_model_path"]
        == first.draft_asset_path
    )


@pytest.mark.parametrize("weights", ["", "org/custom-target"])
def test_native_mtp_reuses_the_resolved_target_checkpoint(weights):
    row = resolved(
        recipe(
            weights_revision="target-revision",
            model_weights=weights,
            sglang_cfg={"speculative_algorithm": "NEXTN"},
        )
    )
    assert row.draft_asset_path is None
    assert row.inference_settings["speculative_draft_model_path"] == row.asset_path


def test_trainer_revision_tracks_model_and_trainer_env():
    base = resolved(recipe(model="org/model-a", trainer_env={"A": "1"}))
    changed_model = resolved(recipe(model="org/model-b", trainer_env={"A": "1"}))
    changed_env = resolved(recipe(model="org/model-a", trainer_env={"A": "2"}))
    changed_inf = resolved(
        recipe(model="org/model-a", trainer_env={"A": "1"}, inference_env={"B": "2"})
    )
    changed_max = resolved(
        recipe(model="org/model-a", trainer_env={"A": "1"}, trainer_max_instances=8)
    )
    assert base.trainer_revision() != changed_model.trainer_revision()
    assert base.trainer_revision() != changed_env.trainer_revision()
    assert base.trainer_revision() == changed_inf.trainer_revision()
    assert base.trainer_revision() == changed_max.trainer_revision()
    assert base.trainer_identity() == changed_max.trainer_identity()


def test_trainer_refresh_changes_revision_and_is_omitted_when_unset():
    base = resolved(recipe(model="org/model-a"))
    refreshed = base.model_copy(update={"trainer_refresh": "abc"})
    assert "trainer_refresh" not in base.model_dump()
    assert base.trainer_revision() != refreshed.trainer_revision()
    restored = DeploymentConfig.from_registry(refreshed.model_dump(mode="json"))
    assert restored.trainer_revision() == refreshed.trainer_revision()
