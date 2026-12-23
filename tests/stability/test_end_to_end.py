from __future__ import annotations

import asyncio
import base64
import json
import math
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import tinker
from fastapi import FastAPI
from tinker import types
from tinker.types.forward_backward_input import ForwardBackwardInput

from spindle.control_plane import ControlPlane, create_control_plane_app
from spindle.engine.api import Command
from spindle.inference.bulletin import SnapshotBulletin
from spindle.inference.lora_sidecar import create_app as create_sidecar_app
from spindle.inference.sampling import sample_task
from spindle.providers import SamplingTask
from spindle.providers.local import (
    InMemoryKeyValueStore,
    LocalEnginePlatform,
    LocalSamplingTaskPlatform,
)
from spindle.stability import InMemoryCaptureStore, StabilityInfo
from spindle.tinker import (
    ServiceClient as SpindleServiceClient,
    StabilitySamplingClient,
    create_sampling_client,
)
from tests.support import TinkerStubExecutor, serve

pytestmark = pytest.mark.usefixtures("sdk_garbage_collected_off_loop")

_AUTH_HEADERS = {"x-api-key": "tml-test"}


def _make_definition(
    definition_id: str,
    model: str,
    *,
    parameterization: str = "lora",
    stability_info: dict[str, Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        definition_id=definition_id,
        name=definition_id,
        model=model,
        weights_repo=model,
        parameterization=parameterization,
        max_context_length=4096,
        stability_info=stability_info or {},
    )


def _make_control_plane(
    definitions: tuple[SimpleNamespace, ...],
    sampler_fn: Callable[[SamplingTask], Any],
    *,
    engines: LocalEnginePlatform | None = None,
    capture_store: InMemoryCaptureStore | None = None,
) -> tuple[ControlPlane, FastAPI]:
    plane = ControlPlane(
        InMemoryKeyValueStore(),
        engines
        or LocalEnginePlatform(definitions[0].definition_id, TinkerStubExecutor),
        sampling_tasks=LocalSamplingTaskPlatform(sampler_fn),
        capture_store=capture_store,
    )
    app = create_control_plane_app(
        plane, definitions, api_key="tml-test", retrieve_window=5.0
    )
    return plane, app


def _create_sampling_session(
    url: str, session_id: str, seq_id: int, base_model: str
) -> str:
    return httpx.post(
        f"{url}/api/v1/create_sampling_session",
        headers=_AUTH_HEADERS,
        json={
            "session_id": session_id,
            "sampling_session_seq_id": seq_id,
            "base_model": base_model,
        },
    ).json()["sampling_session_id"]


def _post_asample(
    url: str, sampling_session_id: str, seq_id: int, **extra: object
) -> httpx.Response:
    return httpx.post(
        f"{url}/api/v1/asample",
        headers=_AUTH_HEADERS,
        json={
            "sampling_session_id": sampling_session_id,
            "seq_id": seq_id,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]},
            "sampling_params": {"max_tokens": 2},
            **extra,
        },
    )


@pytest.mark.parametrize(
    ("sdk_style", "prob_mode"),
    [("helper", "support"), ("drop_in", "support"), ("drop_in", "top_k")],
)
def test_full_sdk_to_sidecar_to_capture_store_to_engine_roundtrip(
    tmp_path: Path, sdk_style: str, prob_mode: str
) -> None:
    store = InMemoryCaptureStore()
    seen_commands: list[ForwardBackwardInput] = []
    is_top_k = prob_mode == "top_k"

    class _CapturingExecutor(TinkerStubExecutor):
        async def execute_forward_backward_batch(
            self, executions: tuple[Command, ...]
        ) -> tuple[object, ...]:
            for cmd in executions:
                seen_commands.append(cmd.payload)
            return await super().execute_forward_backward_batch(executions)

    def fake_sglang(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "_spindle_capture" not in body
        assert body.get("return_routed_experts") is True
        assert body.get("return_sampling_mask") is True
        assert body.get("sampling_logprobs_mode") == prob_mode
        assert body["sampling_params"]["top_k"] == (-1 if is_top_k else 64)
        prompt = body["input_ids"]
        response = [42, 99] if is_top_k else [42, 43]
        routes = np.arange((len(prompt) + len(response) - 1) * 2 * 4, dtype="<i4")
        meta: dict[str, object] = {
            "finish_reason": {"type": "stop"},
            "output_token_logprobs": [
                [math.log(0.6 if is_top_k else 0.75), response[0]],
                [math.log(0.05 if is_top_k else 0.75), response[1]],
            ],
            "routed_experts": base64.b64encode(routes.tobytes()).decode("ascii"),
            "output_token_sampling_mask": (
                [[42, 43], [10, 11]] if is_top_k else [[42, 99], [43, 98]]
            ),
            "output_token_sampling_logprobs": (
                [
                    [math.log(0.6), math.log(0.25)],
                    [math.log(0.5), math.log(0.3)],
                ]
                if is_top_k
                else [
                    [math.log(0.75), math.log(0.25)],
                    [math.log(0.75), math.log(0.25)],
                ]
            ),
        }
        if is_top_k:
            meta["output_token_sampling_selected_logprobs"] = [
                math.log(0.6),
                math.log(0.05),
            ]
        return httpx.Response(200, json={"meta_info": meta})

    sidecar_app = create_sidecar_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(fake_sglang),
        capture_store=store,
        capture_num_layers=2,
        capture_experts_per_token=4,
    )

    class _SidecarSampler:
        async def __call__(self, task: SamplingTask) -> dict:
            async with (
                sidecar_app.router.lifespan_context(sidecar_app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=sidecar_app),
                    base_url="http://sidecar",
                ) as client,
            ):
                result = await sample_task(
                    {
                        "request_id": task.request_id,
                        "session_id": task.session_id,
                        "sampling_session_id": task.sampling_session_id,
                        "payload": task.payload,
                        "capture_plan": task.capture_plan,
                    },
                    "http://sidecar",
                    client=client,
                )
            for seq in result["sequences"]:
                assert "replay" not in seq
            return result

    engines = LocalEnginePlatform(
        "test-def",
        lambda: _CapturingExecutor(),
        capture_store=store,
    )
    definitions = (
        _make_definition(
            "test-def",
            "Qwen/Qwen3-8B",
            stability_info={
                "routed_experts": "allowed",
                "sampling_mask": "default",
                "sampling_probabilities": "allowed",
                "sampling_mask_top_k": 64,
            },
        ),
    )

    plane, app = _make_control_plane(
        definitions,
        _SidecarSampler(),
        engines=engines,
        capture_store=store,
    )

    with serve(app) as url:
        requested = StabilityInfo(
            routed_experts=True,
            sampling_probabilities=True,
            sampling_probabilities_mode="top_k" if is_top_k else None,
        )
        if sdk_style == "drop_in":
            service = SpindleServiceClient(base_url=url, api_key="tml-test")
            training = service.create_lora_training_client(base_model="Qwen/Qwen3-8B")
            sampler = service.create_sampling_client(
                base_model="Qwen/Qwen3-8B", record_stability_info=requested
            )
        else:
            service = tinker.ServiceClient(base_url=url, api_key="tml-test")
            training = service.create_lora_training_client(base_model="Qwen/Qwen3-8B")
            sampler = create_sampling_client(
                service, base_model="Qwen/Qwen3-8B", record_stability_info=requested
            )
        prompt_tokens = [10, 11, 12]
        sample_resp = sampler.sample(
            prompt=types.ModelInput.from_ints(prompt_tokens),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=4, temperature=0.8),
        ).result()
        seq = sample_resp.sequences[0]
        assert seq.tokens == ([42, 99] if is_top_k else [42, 43])
        assert seq.sequence_id

        tokens = prompt_tokens + seq.tokens
        datum = types.Datum(
            model_input=types.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": tokens[1:],
                "advantages": [0.0, 0.0, 1.0, 1.0],
            },
        ).with_provenance(
            model_input=[
                tinker.PromptProvenanceSpan(
                    sequence_id=seq.sequence_id, offset=0, length=len(prompt_tokens)
                ),
                tinker.SampledProvenanceSpan(
                    sequence_id=seq.sequence_id,
                    offset=0,
                    length=len(seq.tokens) - 1,
                ),
            ],
            loss_fn_inputs=[
                tinker.PromptProvenanceSpan(
                    sequence_id=seq.sequence_id,
                    offset=1,
                    length=len(prompt_tokens) - 1,
                ),
                tinker.SampledProvenanceSpan(
                    sequence_id=seq.sequence_id,
                    offset=0,
                    length=len(seq.tokens),
                ),
            ],
        )
        fb = training.forward_backward([datum], loss_fn="score_centered_mis").result()
        assert fb is not None

        assert len(seen_commands) == 1
        delivered = seen_commands[0]
        delivered_inputs = delivered.data[0].loss_fn_inputs
        assert "routed_experts" in delivered_inputs
        assert delivered_inputs["routed_experts"].shape == [4, 2, 4]
        assert "sampling_mask_ids" in delivered_inputs
        assert "sampling_mask_offsets" in delivered_inputs
        assert "sampling_mask_logprobs" in delivered_inputs
        expected_cfg = (
            {"sampling_temperature": 0.8, "head_tail": 1.0}
            if is_top_k
            else {"sampling_temperature": 0.8}
        )
        assert delivered.loss_fn_config == expected_cfg
        if is_top_k:
            np.testing.assert_allclose(
                delivered_inputs["logprobs"].to_numpy()[2:],
                [math.log(0.6), math.log(0.05)],
                rtol=1e-5,
            )
            with pytest.raises(
                tinker.RequestFailedError, match="requires complete sampling support"
            ):
                training.forward_backward([datum], loss_fn="mis").result()
            ce_datum = types.Datum(
                model_input=types.ModelInput.from_ints(tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": tokens[1:],
                    "weights": [0.0, 0.0, 1.0, 1.0],
                },
            ).with_provenance(
                model_input=datum.model_input_spans,
                loss_fn_inputs=datum.loss_fn_input_spans,
            )
            training.forward_backward([ce_datum], loss_fn="cross_entropy").result()
            assert "sampling_mask_ids" not in seen_commands[-1].data[0].loss_fn_inputs
            explicit_datum = types.Datum(
                model_input=types.ModelInput.from_ints(tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": tokens[1:],
                    "advantages": [0.0, 0.0, 1.0, 1.0],
                    "logprobs": [0.0, 0.0, math.log(0.6), math.log(0.4)],
                    "sampling_mask_ids": types.TensorData(
                        data=[42, 43, 42, 43], dtype="int64", shape=[4]
                    ),
                    "sampling_mask_offsets": types.TensorData(
                        data=[0, 0, 0, 2, 4], dtype="int64", shape=[5]
                    ),
                    "sampling_mask_logprobs": types.TensorData(
                        data=[
                            math.log(0.6),
                            math.log(0.4),
                            math.log(0.6),
                            math.log(0.4),
                        ],
                        dtype="float32",
                        shape=[4],
                    ),
                },
            )
            with pytest.raises(
                tinker.RequestFailedError, match="cannot mix explicit sampling_mask"
            ):
                training.forward_backward(
                    [datum, explicit_datum], loss_fn="score_centered"
                ).result()
            # Same guard when explicit sampling_mask_ids appears on a datum that also has provenance spans.
            explicit_with_prov = explicit_datum.with_provenance(
                model_input=datum.model_input_spans,
                loss_fn_inputs=datum.loss_fn_input_spans,
            )
            with pytest.raises(
                tinker.RequestFailedError, match="cannot mix explicit sampling_mask"
            ):
                training.forward_backward(
                    [datum, explicit_with_prov], loss_fn="score_centered"
                ).result()
        else:
            with pytest.raises(
                tinker.RequestFailedError,
                match="head_tail=1 cannot be used with complete sampling support captures",
            ):
                training.forward_backward(
                    [datum],
                    loss_fn="score_centered",
                    loss_fn_config={"head_tail": 1.0},
                ).result()

        session_id = service.holder.get_session_id()
        resp = httpx.post(
            f"{url}/api/v1/sessions/{session_id}/finish",
            headers={"x-api-key": "tml-test"},
            json={"reason": {"type": "done"}},
        )
        assert resp.status_code == 200

    assert asyncio.run(store.read_sequence(session_id, seq.sequence_id)) is not None
    asyncio.run(plane.sweep_idle_sessions(0.0))
    assert asyncio.run(store.read_sequence(session_id, seq.sequence_id)) is None


def test_recipe_off_policy_rejects_first_sample_call() -> None:
    definitions = (
        _make_definition(
            "test-def", "Qwen/Qwen3-8B", stability_info={"routed_experts": "off"}
        ),
    )
    _, app = _make_control_plane(definitions, lambda task: {"sequences": []})
    with serve(app) as url:
        service = tinker.ServiceClient(base_url=url, api_key="tml-test")
        sampler = create_sampling_client(
            service,
            base_model="Qwen/Qwen3-8B",
            record_stability_info={"routed_experts": True},
        )
        with pytest.raises(tinker.BadRequestError, match=r"routed_experts.*disabled"):
            sampler.sample(
                prompt=types.ModelInput.from_ints([1, 2]),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=2),
            ).result()


def test_forged_capture_plan_is_stripped_and_fft_is_rejected() -> None:
    seen_tasks: list[SamplingTask] = []

    async def sampler_fn(task: SamplingTask) -> dict:
        seen_tasks.append(task)
        return {
            "type": "sample",
            "sequences": [{"tokens": [1], "stop_reason": "stop"}],
        }

    definitions = (
        _make_definition(
            "lora-def", "Qwen/Qwen3-8B", stability_info={"routed_experts": "off"}
        ),
        _make_definition(
            "fft-def",
            "Qwen/Qwen3-4B",
            parameterization="full",
            stability_info={"sampling_mask": "allowed"},
        ),
    )
    _, app = _make_control_plane(definitions, sampler_fn)
    with serve(app) as url:
        sid = httpx.post(
            f"{url}/api/v1/create_session", headers=_AUTH_HEADERS, json={}
        ).json()["session_id"]
        lora_ss = _create_sampling_session(url, sid, 0, "Qwen/Qwen3-8B")
        resp = _post_asample(
            url,
            lora_ss,
            0,
            record_stability_info=False,
            _stability_capture_plan={"routed_experts": True},
        )
        assert resp.status_code == 200
        future = httpx.post(
            f"{url}/api/v1/retrieve_future",
            headers=_AUTH_HEADERS,
            json={"request_id": resp.json()["request_id"]},
        )
        assert future.status_code == 200
        assert len(seen_tasks) == 1
        assert seen_tasks[0].capture_plan is None
        assert "_stability_capture_plan" not in seen_tasks[0].payload

        fft_ss = _create_sampling_session(url, sid, 1, "Qwen/Qwen3-4B")
        fft_resp = _post_asample(url, fft_ss, 0, record_stability_info=True)
        assert fft_resp.status_code == 400
        assert "full-parameter" in fft_resp.text

        # No-op stability dicts succeed on FFT pools without resolving a capture plan.
        for idx, noop in enumerate(({}, {"routed_experts": False}), start=1):
            noop_resp = _post_asample(url, fft_ss, idx, record_stability_info=noop)
            assert noop_resp.status_code == 200
            noop_future = httpx.post(
                f"{url}/api/v1/retrieve_future",
                headers=_AUTH_HEADERS,
                json={"request_id": noop_resp.json()["request_id"]},
            )
            assert noop_future.status_code == 200
            assert seen_tasks[-1].capture_plan is None

        # Legacy by-value replay flags are rejected with a migration message.
        mixed_resp = _post_asample(
            url,
            lora_ss,
            1,
            return_routed_experts=True,
        )
        assert mixed_resp.status_code == 400
        assert "has been removed" in mixed_resp.text


def test_speculative_auto_capture_requires_bounded_support() -> None:
    policy = {"sampling_mask": "default", "sampling_probabilities": "default"}
    definition = _make_definition("speculative", "model", stability_info=policy)
    definition.backend = "loom"
    definition.inference_settings = {"speculative_algorithm": "DFLASH"}

    async def sample(task: SamplingTask) -> dict[str, object]:
        assert task.capture_plan is not None
        assert task.capture_plan["sampling_probabilities"]
        assert (
            task.capture_plan.get("sampling_probabilities_mode", "support") == "support"
        )
        return {"type": "sample", "sequences": [{"tokens": [1], "stop_reason": "stop"}]}

    _, app = _make_control_plane((definition,), sample)
    with serve(app) as url:
        service = tinker.ServiceClient(base_url=url, api_key="tml-test")
        sampler = create_sampling_client(
            service, base_model=definition.model, record_stability_info=True
        )
        prompt = types.ModelInput.from_ints([1, 2])
        with pytest.raises(tinker.BadRequestError, match="bounded top_k"):
            sampler.sample(
                prompt=prompt,
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=2, top_k=-1, top_p=1.0),
            ).result()
        result = sampler.sample(
            prompt=prompt,
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=2, top_k=64),
        ).result()
        assert result.sequences[0].tokens == [1]


@pytest.mark.parametrize("field", ["sampling_mask", "sampling_probabilities"])
def test_speculative_capture_rejects_min_p(field: str) -> None:
    definition = _make_definition(
        "speculative",
        "model",
        stability_info={
            "sampling_mask": "allowed",
            "sampling_probabilities": "allowed",
        },
    )
    definition.inference_settings = {"speculative_algorithm": "DFLASH"}
    _, app = _make_control_plane(
        (definition,), lambda task: pytest.fail("unexpected sample")
    )
    with serve(app) as url:
        sid = httpx.post(
            f"{url}/api/v1/create_session", headers=_AUTH_HEADERS, json={}
        ).json()["session_id"]
        ss = _create_sampling_session(url, sid, 0, "model")
        resp = _post_asample(
            url,
            ss,
            0,
            sampling_params={"max_tokens": 2, "top_k": 64, "min_p": 0.1},
            record_stability_info={field: True},
        )
        assert resp.status_code == 400
        assert "min_p=0" in resp.text


def test_loom_rejects_unfiltered_capture_with_rescaled_logits() -> None:
    definition = _make_definition(
        "loom",
        "model",
        stability_info={
            "sampling_mask": "allowed",
            "sampling_probabilities": "allowed",
        },
    )
    definition.backend = "loom"
    _, app = _make_control_plane(
        (definition,), lambda task: pytest.fail("unexpected sample")
    )
    with serve(app) as url:
        sid = httpx.post(
            f"{url}/api/v1/create_session", headers=_AUTH_HEADERS, json={}
        ).json()["session_id"]
        ss = _create_sampling_session(url, sid, 0, "model")
        resp = _post_asample(
            url,
            ss,
            0,
            sampling_params={"max_tokens": 2, "temperature": 0.8},
            record_stability_info={"sampling_probabilities": True},
        )
        assert resp.status_code == 400
        assert "temperature=1" in resp.text


def test_asample_strict_opt_in_and_bare_true_fail_fast() -> None:
    seen_tasks: list[SamplingTask] = []

    async def sampler_fn(task: SamplingTask) -> dict:
        seen_tasks.append(task)
        return {
            "type": "sample",
            "sequences": [{"tokens": [1], "stop_reason": "stop"}],
        }

    definitions = (
        _make_definition(
            "allowed-def",
            "Qwen/Qwen3-8B",
            stability_info={"routed_experts": "allowed", "sampling_mask": "allowed"},
        ),
        _make_definition(
            "default-def",
            "Qwen/Qwen3-4B",
            stability_info={
                "routed_experts": "default",
                "sampling_mask": "allowed",
                "sampling_probabilities": "allowed",
            },
        ),
    )
    _, app = _make_control_plane(definitions, sampler_fn)
    with serve(app) as url:
        sid = httpx.post(
            f"{url}/api/v1/create_session", headers=_AUTH_HEADERS, json={}
        ).json()["session_id"]
        allowed_ss = _create_sampling_session(url, sid, 0, "Qwen/Qwen3-8B")

        # Bare record_stability_info=True on an all-"allowed" recipe fails fast with HTTP 400.
        resp = _post_asample(url, allowed_ss, 0, record_stability_info=True)
        assert resp.status_code == 400
        assert "routed_experts, sampling_mask" in resp.text

        # Explicit StabilityInfo(sampling_probabilities=True) does not capture routed_experts="default".
        default_ss = _create_sampling_session(url, sid, 1, "Qwen/Qwen3-4B")
        explicit_resp = _post_asample(
            url,
            default_ss,
            0,
            record_stability_info=StabilityInfo(sampling_probabilities=True).model_dump(
                exclude_none=True
            ),
        )
        assert explicit_resp.status_code == 200
        future = httpx.post(
            f"{url}/api/v1/retrieve_future",
            headers=_AUTH_HEADERS,
            json={"request_id": explicit_resp.json()["request_id"]},
        )
        assert future.status_code == 200
        assert len(seen_tasks) == 1
        assert seen_tasks[0].capture_plan is not None
        assert seen_tasks[0].capture_plan["sampling_probabilities"] is True
        assert seen_tasks[0].capture_plan["sampling_mask"] is True
        assert seen_tasks[0].capture_plan["routed_experts"] is False


def test_stability_sampling_client_unwraps_future_subclass_and_delegates_sample_async() -> (
    None
):
    class _Inner(tinker.SamplingClient):
        def __init__(self) -> None:
            pass

        def sample(self, **kwargs: object) -> Future[str]:
            fut: Future[str] = Future()
            fut.set_result("sync_future")
            return fut

        async def sample_async(self, **kwargs: object) -> str:
            return "async_ok"

    inner = _Inner()

    class _BackcompatFuture(tinker.SamplingClient):
        def __init__(self) -> None:
            pass

        def result(self) -> tinker.SamplingClient:
            return inner

    bare_true = StabilitySamplingClient(inner, record_stability_info=True)
    assert bare_true.record_stability_info is True

    for noop in (False, {}, StabilityInfo(), {"routed_experts": False}):
        wrapped = StabilitySamplingClient(
            _BackcompatFuture(), record_stability_info=noop
        )
        assert wrapped._client is inner
        assert (
            wrapped.sample(
                prompt=types.ModelInput.from_ints([1]),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1),
            ).result()
            == "sync_future"
        )
        result = asyncio.run(
            wrapped.sample_async(
                prompt=types.ModelInput.from_ints([1]),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1),
            )
        )
        assert result == "async_ok"
        with pytest.raises(ValueError, match="requires record_stability_info"):
            wrapped.sample(
                prompt=types.ModelInput.from_ints([1]),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1),
                routed_experts_start_len=1,
            )
        with pytest.raises(ValueError, match="requires record_stability_info"):
            asyncio.run(
                wrapped.sample_async(
                    prompt=types.ModelInput.from_ints([1]),
                    num_samples=1,
                    sampling_params=types.SamplingParams(max_tokens=1),
                    routed_experts_start_len=1,
                )
            )


def test_multiturn_incremental_routed_experts_start_len_end_to_end(
    tmp_path: Path,
) -> None:
    store = InMemoryCaptureStore()
    seen_commands: list[ForwardBackwardInput] = []
    seen_start_lens: list[int] = []

    class _CapturingExecutor(TinkerStubExecutor):
        async def execute_forward_backward_batch(
            self, executions: tuple[Command, ...]
        ) -> tuple[object, ...]:
            for cmd in executions:
                seen_commands.append(cmd.payload)
            return await super().execute_forward_backward_batch(executions)

    # Deterministic per-global-position routes: row i fills with (i + 1) across 2x4.
    def fake_sglang(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body.get("return_routed_experts") is True
        start_len = int(body["routed_experts_start_len"])
        seen_start_lens.append(start_len)
        prompt = body["input_ids"]
        response = [20, 21] if len(prompt) == 3 else [40, 41]
        total_inputs = len(prompt) + len(response) - 1
        rows = np.stack(
            [
                np.full((2, 4), pos + 1, dtype=np.uint8)
                for pos in range(start_len, total_inputs)
            ],
            axis=0,
        )
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [
                        [math.log(0.75), response[0]],
                        [math.log(0.75), response[1]],
                    ],
                    "routed_experts": base64.b64encode(rows.tobytes()).decode("ascii"),
                    "routed_experts_dtype": "uint8",
                }
            },
        )

    sidecar_app = create_sidecar_app(
        SnapshotBulletin(tmp_path / "bulletin"),
        "http://sglang",
        transport=httpx.MockTransport(fake_sglang),
        capture_store=store,
        capture_num_layers=2,
        capture_experts_per_token=4,
    )

    class _SidecarSampler:
        async def __call__(self, task: SamplingTask) -> dict:
            async with (
                sidecar_app.router.lifespan_context(sidecar_app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=sidecar_app),
                    base_url="http://sidecar",
                ) as client,
            ):
                return await sample_task(
                    {
                        "request_id": task.request_id,
                        "session_id": task.session_id,
                        "sampling_session_id": task.sampling_session_id,
                        "payload": task.payload,
                        "capture_plan": task.capture_plan,
                    },
                    "http://sidecar",
                    client=client,
                )

    engines = LocalEnginePlatform(
        "moe-lora",
        lambda: _CapturingExecutor(),
        capture_store=store,
    )
    definitions = (
        SimpleNamespace(
            definition_id="moe-lora",
            name="moe-lora",
            model="Qwen/Qwen3-8B",
            weights_repo="Qwen/Qwen3-8B",
            parameterization="lora",
            max_context_length=4096,
            stability_info={
                "routed_experts": "default",
                "sampling_mask": "allowed",
                "sampling_probabilities": "allowed",
                "ttl_seconds": 3600,
            },
        ),
    )
    control_plane = ControlPlane(
        InMemoryKeyValueStore(),
        engines,
        sampling_tasks=LocalSamplingTaskPlatform(_SidecarSampler()),
        capture_store=store,
    )
    app = create_control_plane_app(
        control_plane, definitions, api_key="tml-test", retrieve_window=5.0
    )

    with serve(app) as url:
        service = SpindleServiceClient(base_url=url, api_key="tml-test")
        trainer = service.create_lora_training_client(base_model="moe-lora", rank=8)
        sampler = trainer.save_weights_and_get_sampling_client(
            record_stability_info=StabilityInfo(
                routed_experts=True, routed_experts_start_len=4
            )
        )

        # Turn 1: override non-zero client default back to 0 via sample_async.
        turn1 = asyncio.run(
            sampler.sample_async(
                prompt=types.ModelInput.from_ints([10, 11, 12]),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=2, temperature=1.0),
                routed_experts_start_len=0,
            )
        )
        seq1 = turn1.sequences[0]
        assert seq1.sequence_id is not None

        # Turn 2: append observation [30, 31]; capture from the Turn 1 boundary token (index 4).
        turn2_prompt = [10, 11, 12, 20, 21, 30, 31]
        turn2 = sampler.sample(
            prompt=types.ModelInput.from_ints(turn2_prompt),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=2, temperature=1.0),
        ).result()
        seq2 = turn2.sequences[0]
        assert seq2.sequence_id is not None
        assert seen_start_lens == [0, 4]

        # Out-of-bounds start_len (> prompt length) is rejected at /api/v1/asample.
        with pytest.raises(tinker.APIStatusError) as exc_info:
            sampler.sample(
                prompt=types.ModelInput.from_ints([10, 11, 12]),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=2, temperature=1.0),
                routed_experts_start_len=4,
            ).result()
        assert exc_info.value.status_code == 400

        # Assemble 2-turn datum using Turn 1 for [0:4) and Turn 2 for [4:8).
        full_tokens = turn2_prompt + [40, 41]
        datum = types.Datum(
            model_input=types.ModelInput.from_ints(full_tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(
                    data=full_tokens[1:], dtype="int64", shape=[len(full_tokens) - 1]
                ),
                "weights": types.TensorData(
                    data=[1.0] * (len(full_tokens) - 1),
                    dtype="float32",
                    shape=[len(full_tokens) - 1],
                ),
            },
            model_input_spans=[
                types.PromptProvenanceSpan(
                    sequence_id=seq1.sequence_id, offset=0, length=3
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq1.sequence_id, offset=0, length=1
                ),
                types.PromptProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=4, length=3
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=0, length=1
                ),
            ],
            loss_fn_input_spans=[
                types.PromptProvenanceSpan(
                    sequence_id=seq1.sequence_id, offset=1, length=2
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq1.sequence_id, offset=0, length=2
                ),
                types.PromptProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=5, length=2
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=0, length=2
                ),
            ],
        )
        trainer.forward_backward([datum], loss_fn="cross_entropy").result()
        assert len(seen_commands) == 1
        assembled = seen_commands[0].data[0].loss_fn_inputs["routed_experts"]
        assert assembled.shape == [8, 2, 4]
        expected = np.stack(
            [np.full((2, 4), pos + 1, dtype=np.int64) for pos in range(8)], axis=0
        )
        np.testing.assert_array_equal(assembled.to_numpy(), expected)

        # Referencing Turn 2 prompt tokens before routed_experts_start_len=4 fails loudly.
        bad_datum = types.Datum(
            model_input=types.ModelInput.from_ints(full_tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(
                    data=full_tokens[1:], dtype="int64", shape=[len(full_tokens) - 1]
                ),
                "weights": types.TensorData(
                    data=[1.0] * (len(full_tokens) - 1),
                    dtype="float32",
                    shape=[len(full_tokens) - 1],
                ),
            },
            model_input_spans=[
                types.PromptProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=0, length=7
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=0, length=1
                ),
            ],
            loss_fn_input_spans=[
                types.PromptProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=1, length=6
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq2.sequence_id, offset=0, length=2
                ),
            ],
        )
        with pytest.raises(
            tinker.RequestFailedError, match="starts before routed_experts_start_len=4"
        ):
            trainer.forward_backward([bad_datum], loss_fn="cross_entropy").result()

        # Bare record_stability_info=True rejects non-zero routed_experts_start_len.
        bare_sampler = trainer.save_weights_and_get_sampling_client(
            record_stability_info=True
        )
        with pytest.raises(
            ValueError,
            match=r"requires explicit StabilityInfo\(routed_experts=True, \.\.\.\)",
        ):
            bare_sampler.sample(
                prompt=types.ModelInput.from_ints(turn2_prompt),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=2, temperature=1.0),
                routed_experts_start_len=4,
            )
        bare_sampler.sample(
            prompt=types.ModelInput.from_ints(turn2_prompt),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=2, temperature=1.0),
            routed_experts_start_len=0,
        ).result()
        assert seen_start_lens == [0, 4, 0]

        # Explicit StabilityInfo without routed_experts=True does not auto-enable routed_experts.
        probs_only_sampler = trainer.save_weights_and_get_sampling_client(
            record_stability_info=StabilityInfo(sampling_probabilities=True)
        )
        with pytest.raises(
            tinker.BadRequestError, match="requires routed_experts capture"
        ):
            probs_only_sampler.sample(
                prompt=types.ModelInput.from_ints(turn2_prompt),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=2, temperature=1.0),
                routed_experts_start_len=4,
            ).result()
