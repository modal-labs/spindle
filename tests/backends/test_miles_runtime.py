import asyncio
import importlib.util
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tinker import Datum, ModelInput, TensorData

from spindle.backends import ForwardBatch, ForwardItem
from spindle.backends.miles_runtime import runtime as miles_runtime
from spindle.backends.miles_runtime.data import (
    ExpandedPrompt,
    ImagePrompt,
    pad_slot_rows,
    prepare_batch,
)
from spindle.backends.miles_runtime.token_space_images import TokenSpaceImages
from spindle.backends.miles_runtime.runtime import (
    MilesRuntime,
    _allow_allgather_cp_bshd_multi_lora,
    _allow_context_parallel_multi_lora,
    _array_bridge,
    _configure_actor_spec,
    _materialize_capture,
    _refusal,
    _require_cluster_nodes,
    _worker_env,
)
from spindle.errors import BackendFailed, RequestRejected
from tests.backends.test_miles_data import (
    IMAGE_TOKEN,
    TOKENS_PER_IMAGE,
    FakeImages,
    image,
    image_datum,
    text,
)


def test_worker_env_carries_volume_names_to_other_nodes(monkeypatch):
    """Actors on worker nodes only see what the pre-existing cluster was given."""
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "spindle-checkpoints")
    monkeypatch.setenv("SPINDLE_BULLETIN_VOLUME", "spindle-bulletin")
    monkeypatch.delenv("SPINDLE_BULLETIN_ROOT", raising=False)
    monkeypatch.setenv("SPINDLE_BACKEND_CONFIG", "{}")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/root/.cache/kernel-cache/triton")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/root/.cache/kernel-cache/inductor")
    assert _worker_env() == {
        "SPINDLE_CHECKPOINT_VOLUME": "spindle-checkpoints",
        "SPINDLE_BULLETIN_VOLUME": "spindle-bulletin",
        "TRITON_CACHE_DIR": "/root/.cache/kernel-cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/kernel-cache/inductor",
    }


def test_capture_detaches_upstream_version_directory(tmp_path):
    version = tmp_path / "_version_capture_123"
    version.mkdir()
    (version / "weights").write_bytes(b"weights")
    capture = tmp_path / "capture"
    capture.symlink_to(version.name, target_is_directory=True)
    _materialize_capture(str(capture))
    assert not capture.is_symlink()
    assert (capture / "weights").read_bytes() == b"weights"
    assert not version.exists()


def test_capture_rejects_unrelated_symlink(tmp_path):
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    capture = tmp_path / "capture"
    capture.symlink_to(unrelated.name, target_is_directory=True)
    with pytest.raises(RuntimeError, match="unexpected Miles capture"):
        _materialize_capture(str(capture))
    assert capture.is_symlink()
    assert unrelated.is_dir()


def test_actor_override_preserves_non_multilora_workers():
    class Spec:
        def __init__(self, worker_class):
            self.worker_class = worker_class

        def model_copy(self, *, update):
            return Spec(update["worker_class"])

    specs = SimpleNamespace(_compute_spec_trainer=lambda name: Spec(name))
    _configure_actor_spec(specs)
    once = specs._compute_spec_trainer
    _configure_actor_spec(specs)
    assert specs._compute_spec_trainer is once
    assert once("fft").worker_class == "fft"
    assert once(
        "miles.backends.megatron_utils.lora.actor.MultiLoRATrainRayActor"
    ).worker_class == ("spindle.backends.miles_runtime.actor.SpindleMilesTrainRayActor")


class _FakeRay:
    def __init__(self, node_states):
        self._node_states = iter(node_states)

    def nodes(self):
        return next(self._node_states)


class _FakeTime:
    def __init__(self):
        self.current = 0.0

    def monotonic(self):
        self.current += 1.0
        return self.current

    def sleep(self, _seconds):
        pass


def test_require_cluster_nodes_waits_for_nodes_to_register(monkeypatch):
    monkeypatch.setattr(miles_runtime, "time", _FakeTime())
    ray = _FakeRay(
        [
            [{"Alive": True, "Resources": {"GPU": 8}}],
            [
                {"Alive": True, "Resources": {"GPU": 8}},
                {"Alive": True, "Resources": {"GPU": 8}},
            ],
        ]
    )

    _require_cluster_nodes(ray, nodes=2, world_size=16, timeout=10.0)


def test_require_cluster_nodes_rejects_gpus_on_one_node(monkeypatch):
    monkeypatch.setattr(miles_runtime, "time", _FakeTime())
    ray = _FakeRay([[{"Alive": True, "Resources": {"GPU": 16}}]])

    with pytest.raises(
        BackendFailed,
        match="Ray cluster exposes 16 GPUs on 1 nodes, trainer needs 16 GPUs on 2 nodes",
    ):
        _require_cluster_nodes(ray, nodes=2, world_size=16, timeout=0.0)


def test_require_cluster_nodes_rejects_short_gpu_total(monkeypatch):
    monkeypatch.setattr(miles_runtime, "time", _FakeTime())
    ray = _FakeRay(
        [
            [
                {"Alive": True, "Resources": {"GPU": 8}},
                {"Alive": True, "Resources": {"GPU": 4}},
            ]
        ]
    )

    with pytest.raises(
        BackendFailed,
        match="Ray cluster exposes 12 GPUs on 2 nodes, trainer needs 16 GPUs on 2 nodes",
    ):
        _require_cluster_nodes(ray, nodes=2, world_size=16, timeout=0.0)


def test_upstream_error_result_invalidates_runtime():
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run

    async def error():
        return {"error": "trainer cell lost"}

    with pytest.raises(BackendFailed, match="trainer cell lost"):
        runtime._run(error())
    with pytest.raises(BackendFailed, match="unavailable"):
        runtime._run(error())


@pytest.mark.parametrize(
    ("result", "refusal"),
    [
        ({"error": "refused", "error_category": "user"}, "refused"),
        ([None, {"error": "refused", "error_category": "user"}], "refused"),
        ([{"error": "refused", "error_category": "user"}, {"error": "crashed"}], None),
        ({"error": "crashed"}, None),
        ({"out_of_memory": True, "error": "CUDA out of memory"}, None),
        ([None, {"loss": 1.0}], None),
        (None, None),
    ],
    ids=[
        "single-rank",
        "one-rank-of-many",
        "mixed-with-crash",
        "crash",
        "out-of-memory",
        "success",
        "none",
    ],
)
def test_refusal_accepts_only_user_errors(result, refusal):
    assert _refusal(result) == refusal


@pytest.mark.parametrize(
    "result",
    [
        {"error": "expert targets differ", "error_category": "user"},
        [None, {"error": "expert targets differ", "error_category": "user"}],
    ],
)
def test_refused_request_fails_only_itself(result):
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run

    async def refuse():
        return result

    with pytest.raises(ValueError, match="expert targets differ"):
        runtime._run(refuse())
    assert runtime._failure is None


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"tokens": np.arange(11), "target_len": 10},
            "trains at most 4 per datum",
        ),
        (
            {"tokens": np.array([1, 2, 500]), "target_len": 2},
            "below the model's vocabulary size",
        ),
    ],
)
def test_datum_over_a_trainer_limit_is_rejected_before_dispatch(row, message):
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._args = SimpleNamespace(seq_length=4, vocab_size=100)

    with pytest.raises(RequestRejected, match=message):
        runtime.forward_backward(
            ((0, row),), loss_fn="cross_entropy", loss_fn_config={}, forward_only=False
        )


def test_refusal_mixed_with_a_crash_invalidates_runtime():
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run

    async def mixed():
        return [{"error": "refused", "error_category": "user"}, {"error": "crashed"}]

    with pytest.raises(BackendFailed, match="refused"):
        runtime._run(mixed())
    assert runtime._failure is not None


@pytest.mark.parametrize("commit_fails", [False, True])
@pytest.mark.parametrize("operation", ["save_slot", "export_slot_peft"])
def test_rejected_native_capture_fails_only_its_request(
    tmp_path, monkeypatch, operation, commit_fails
):
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run
    runtime._v020 = SimpleNamespace()
    if commit_fails:
        monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "checkpoints")
        monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(tmp_path))

        async def execute(method, **kwargs):
            assert method == "commit_checkpoint_volume"
            raise RuntimeError("checkpoint volume commit failed on 1 node(s)")

        runtime._trainer = SimpleNamespace(_execute_slots=execute)
    capture = tmp_path / "capture"
    incomplete = tmp_path / ".capture.1234"
    incomplete.mkdir()

    async def written(*args, **kwargs):
        return incomplete

    runtime._bridge = SimpleNamespace(save_slot=written, export_slot=written)
    if operation == "save_slot":
        call = lambda: runtime.save_slot(0, str(capture))  # noqa: E731
    else:
        call = lambda: runtime.export_slot_peft(  # noqa: E731
            slot=0,
            path=str(capture),
            rank=8,
            alpha=16.0,
            base_model="m",
            target_modules=(),
            lora_dropout=0.0,
        )

    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        call()
    assert runtime._failure is None
    assert not capture.exists()
    assert not incomplete.exists()


@pytest.mark.parametrize("location", ["volume", "outside", "unset"])
def test_native_export_materializes_committed_node_files(
    tmp_path, monkeypatch, location
):
    volume = tmp_path / "volume"
    monkeypatch.setenv("SPINDLE_CHECKPOINT_ROOT", str(volume))
    monkeypatch.setenv("SPINDLE_CHECKPOINT_VOLUME", "checkpoints")
    if location == "unset":
        monkeypatch.delenv("SPINDLE_CHECKPOINT_VOLUME")
    root = tmp_path if location == "outside" else volume
    source = root / ".capture.1234"
    source.mkdir(parents=True)
    committed = False

    def remote_files():
        (source / "adapter_config.json").write_text("{}")
        (source / "adapter_model.safetensors").write_bytes(b"peer weights")

    async def execute(method):
        nonlocal committed
        assert method == "commit_checkpoint_volume"
        committed = True

    def reload_volume(action):
        assert action == "reload" and committed
        remote_files()

    async def export(*args):
        if location != "volume":
            remote_files()
        return source

    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run
    runtime._v020 = SimpleNamespace()
    runtime._bridge = SimpleNamespace(export_slot=export)
    runtime._trainer = SimpleNamespace(_execute_slots=execute)
    monkeypatch.setattr(miles_runtime, "sync_checkpoint_volume", reload_volume)
    capture = root / "capture"
    runtime.export_slot_peft(
        slot=0,
        path=str(capture),
        rank=8,
        alpha=16.0,
        base_model="m",
        target_modules=(),
        lora_dropout=0.0,
    )
    assert (capture / "adapter_model.safetensors").read_bytes() == b"peer weights"
    assert committed == (location == "volume")
    assert not source.exists()


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_weights_only_worker_error_invalidates_runtime_before_capture(
    tmp_path, failed_rank
):
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run
    calls = []

    async def execute(method, **kwargs):
        calls.append(method)
        results = [None, None]
        results[failed_rank] = {"error": "save worker lost"}
        return results

    runtime._trainer = SimpleNamespace(_execute_slots=execute)
    capture = str(tmp_path / "capture")
    with pytest.raises(BackendFailed, match="save worker lost"):
        runtime.save_slot(0, capture, include_optimizer=False)
    with pytest.raises(BackendFailed, match="unavailable"):
        runtime.save_slot(0, capture, include_optimizer=False)
    assert calls == ["save_slot_weights"]
    assert not (tmp_path / "capture").exists()


@pytest.mark.parametrize("fails", [False, True])
def test_context_parallel_guard_restores_args_and_installs_once(fails):
    seen = []

    def validate(args):
        seen.append(args.context_parallel_size)
        if fails:
            raise ValueError("another LoRA constraint failed")

    lora_arguments = SimpleNamespace(validate_multi_lora_args=validate)
    _allow_context_parallel_multi_lora(lora_arguments)
    once = lora_arguments.validate_multi_lora_args
    _allow_context_parallel_multi_lora(lora_arguments)
    assert lora_arguments.validate_multi_lora_args is once
    args = SimpleNamespace(context_parallel_size=8)
    if fails:
        with pytest.raises(ValueError, match="another LoRA constraint"):
            once(args)
    else:
        once(args)
    assert seen == [1]
    assert args.context_parallel_size == 8


@pytest.mark.parametrize(
    "context_parallel_size, estimator, rejected",
    [
        (4, "ppo", True),
        (4, "reinforce_plus_plus", True),
        (1, "ppo", False),
        (1, "reinforce_plus_plus", False),
        (4, "reinforce_baseline", False),
    ],
)
def test_context_parallel_guard_rejects_full_length_advantage_estimators(
    context_parallel_size, estimator, rejected
):
    lora_arguments = SimpleNamespace(validate_multi_lora_args=lambda args: None)
    _allow_context_parallel_multi_lora(lora_arguments)
    args = SimpleNamespace(
        context_parallel_size=context_parallel_size, advantage_estimator=estimator
    )
    if rejected:
        with pytest.raises(
            ValueError, match=f"--advantage-estimator {estimator}"
        ) as err:
            lora_arguments.validate_multi_lora_args(args)
        assert "--context-parallel-size 1" in str(err.value)
    else:
        lora_arguments.validate_multi_lora_args(args)
    assert args.context_parallel_size == context_parallel_size


@pytest.mark.parametrize(
    "allgather_cp, qkv_format, seen",
    [
        (True, "bshd", [False]),
        (True, "thd", [False]),
        (True, "sbhd", [True]),
        (False, "bshd", [False]),
    ],
)
def test_allgather_cp_guard_is_skipped_for_bshd_and_thd(allgather_cp, qkv_format, seen):
    checked = []
    lora_arguments = SimpleNamespace(
        validate_multi_lora_args=lambda args: checked.append(args.allgather_cp)
    )
    _allow_allgather_cp_bshd_multi_lora(lora_arguments)
    args = SimpleNamespace(allgather_cp=allgather_cp, qkv_format=qkv_format)
    lora_arguments.validate_multi_lora_args(args)
    assert checked == seen
    assert args.allgather_cp is allgather_cp


@pytest.fixture
def bridge_store(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    class MilesBackend:
        def __init__(
            self, trainer: SimpleNamespace, router_url: str, dp_size: int = 1
        ) -> None:
            self.trainer = trainer

    def build_train_data(slot_datums: Sequence[tuple[int, dict]]) -> dict:
        rows = [row for _, row in slot_datums]
        data: dict = {"tokens": [row["tokens"] for row in rows]}
        for source, target in (
            ("weights", "loss_weights"),
            ("advantages", "advantages"),
            ("sampling_logprobs", "rollout_log_probs"),
        ):
            if source in rows[0]:
                data[target] = [row[source] for row in rows]
        return data

    store = SimpleNamespace(values=[], removed=[])
    store.put = lambda value, value_spec: store.values.append(value) or 0
    store.remove = store.removed.append
    monkeypatch.setattr(
        miles_runtime,
        "tinker_runtime",
        SimpleNamespace(
            MilesBackend=MilesBackend,
            _build_train_data=build_train_data,
            ROLLOUT_DATA_VALUE_SPEC={},
        ),
        raising=False,
    )
    monkeypatch.setattr(
        miles_runtime,
        "object_store",
        SimpleNamespace(get_instance=lambda: store),
        raising=False,
    )

    return store


def test_array_bridge_keeps_the_miles_contract(bridge_store: SimpleNamespace) -> None:
    """Rows go to the workers as arrays (RL fields as tensors, which Miles
    slices per context-parallel rank) and come back ordered by sample index."""

    async def forward_backward(*, batch_id, data_ref):
        per_datum = [
            {
                "sample_index": 1,
                "loss": torch.tensor(2.0),
                "logprobs": torch.full((2,), -2.0),
            },
            {
                "sample_index": 0,
                "loss": torch.tensor(1.0),
                "logprobs": torch.full((3,), -1.0),
            },
        ]
        return [{"per_datum": per_datum}, {"per_datum": per_datum}]

    rows = [
        (
            0,
            {
                "tokens": np.arange(4),
                "target_len": 3,
                "advantages": np.ones(3, np.float32),
                "sampling_logprobs": np.zeros(3, np.float32),
            },
        ),
        (
            1,
            {
                "tokens": np.arange(3),
                "target_len": 2,
                "advantages": np.ones(2, np.float32),
                "sampling_logprobs": np.zeros(2, np.float32),
            },
        ),
    ]
    bridge = _array_bridge(SimpleNamespace(forward_backward=forward_backward))
    outputs = asyncio.run(bridge._execute_batch("forward_backward", 1, rows, "ppo", {}))

    (sent,) = bridge_store.values
    assert [mask.tolist() for mask in sent["loss_masks"]] == [[1, 1, 1], [1, 1]]
    assert all(isinstance(v, torch.Tensor) for v in sent["advantages"])
    assert all(isinstance(v, torch.Tensor) for v in sent["rollout_log_probs"])
    assert [o["loss"] for o in outputs] == [1.0, 2.0]
    assert [o["logprobs"].tolist() for o in outputs] == [[-1.0] * 3, [-2.0] * 2]
    assert outputs[0]["logprobs"].dtype == np.float32
    assert bridge_store.removed == [0]


def test_each_request_in_a_shared_batch_reaches_miles_with_its_own_image(
    bridge_store: SimpleNamespace,
) -> None:
    async def forward_only(*, batch_id: int, data_ref: int) -> list[dict]:
        return [
            {
                "per_datum": [
                    {"sample_index": index, "loss": 0.0, "logprobs": [0.0]}
                    for index in range(len(bridge_store.values[-1]["tokens"]))
                ]
            }
        ]

    first = image_datum(
        text(1), image(b"first", expected_tokens=TOKENS_PER_IMAGE), targets=[0, 0, 0, 2]
    )
    second = image_datum(image(b"second"), text(5), targets=[0, 0, 0, 6])
    batch = ForwardBatch(
        items=(ForwardItem("a", (first,)), ForwardItem("b", (second,))),
        loss_fn="cross_entropy",
    )
    prepared = prepare_batch(
        batch, {"a": 1, "b": 0}, sequence_alignment=4, images=FakeImages()
    )
    padded = pad_slot_rows(prepared.slot_rows, 4)
    bridge = _array_bridge(SimpleNamespace(forward_only=forward_only))
    asyncio.run(bridge._execute_batch("forward_only", 1, padded, "cross_entropy", {}))

    (sent,) = bridge_store.values
    assert prepared.locations == ((1, 0), (0, 0))
    assert [tokens.tolist()[:5] for tokens in sent["tokens"][:2]] == [
        [IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 5, 6],
        [1, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 2],
    ]
    assert sent["multimodal_inputs"] == [
        {"images": ["data:image/png;base64,c2Vjb25k"]},
        {"images": ["data:image/png;base64,Zmlyc3Q="]},
        None,
        None,
    ]
    assert all(IMAGE_TOKEN not in tokens for tokens in sent["tokens"][2:])


def test_an_image_the_processor_cannot_handle_fails_only_its_own_prompt() -> None:
    class Processor:
        async def process(
            self,
            *,
            image_data: list[str],
            input_ids: list[int],
            image_device: str,
            package_output: Callable[[dict], ExpandedPrompt],
        ) -> ExpandedPrompt:
            if image_data == ["corrupt"]:
                raise ValueError(
                    "Error while loading data data:image/png;base64,bm90IGFu...: "
                    "Could not decode image"
                )
            if image_data == ["oversized"]:
                raise RuntimeError("Image size exceeds limit")
            return package_output(
                {
                    "input_ids": torch.tensor([[7, IMAGE_TOKEN, IMAGE_TOKEN, 8]]),
                    "mm_spans": [[(1, 3)]],
                }
            )

    images = object.__new__(TokenSpaceImages)
    images._processor = Processor()
    images._call = asyncio.run

    expanded, corrupt, oversized = images.expand(
        [
            ImagePrompt([7, IMAGE_TOKEN, 8], ["ok"]),
            ImagePrompt([IMAGE_TOKEN], ["corrupt"]),
            ImagePrompt([IMAGE_TOKEN], ["oversized"]),
        ]
    )

    assert expanded.tokens.tolist() == [7, IMAGE_TOKEN, IMAGE_TOKEN, 8]
    assert expanded.image_token_counts == (2,)
    assert str(corrupt) == "Error while loading data <image>: Could not decode image"
    assert isinstance(oversized, ValueError) and "exceeds limit" in str(oversized)


@pytest.mark.parametrize(
    "loss_fn", ["cross_entropy", "importance_sampling", "ppo", "dro"]
)
def test_array_bridge_zero_masks_alignment_and_dp_padding(
    bridge_store: SimpleNamespace, loss_fn: str
) -> None:
    async def forward_backward(*, batch_id: int, data_ref: int) -> list[dict]:
        return [
            {
                "per_datum": [
                    {
                        "sample_index": idx,
                        "loss": torch.tensor(0.0),
                        "logprobs": torch.zeros(len(mask)),
                    }
                    for idx, mask in enumerate(bridge_store.values[-1]["loss_masks"])
                ]
            }
        ]

    inputs = {
        "target_tokens": TensorData(data=[20, 30, 40], dtype="int64", shape=[3]),
    }
    if loss_fn == "cross_entropy":
        inputs["weights"] = TensorData(data=[0.5, 1.0, 2.0], dtype="float32", shape=[3])
    else:
        inputs["advantages"] = TensorData(
            data=[1.5, -0.5, 2.0], dtype="float32", shape=[3]
        )
        inputs["logprobs"] = TensorData(
            data=[-0.4, -1.2, -0.8], dtype="float32", shape=[3]
        )
    batch = ForwardBatch(
        items=(ForwardItem("a", (Datum(ModelInput.from_ints([10, 20, 30]), inputs),)),),
        loss_fn=loss_fn,
        loss_fn_config={"beta": 0.05} if loss_fn == "dro" else {},
    )
    unaligned = prepare_batch(batch, {"a": 0}, sequence_alignment=1)
    aligned = prepare_batch(batch, {"a": 0}, sequence_alignment=8)
    padded_rows = pad_slot_rows(aligned.slot_rows, 2)

    bridge = _array_bridge(SimpleNamespace(forward_backward=forward_backward))
    asyncio.run(
        bridge._execute_batch(
            "forward_backward", 1, unaligned.slot_rows, loss_fn, batch.loss_fn_config
        )
    )
    asyncio.run(
        bridge._execute_batch(
            "forward_backward", 2, padded_rows, loss_fn, batch.loss_fn_config
        )
    )

    ref_sent, padded_sent = bridge_store.values
    assert [mask.tolist() for mask in ref_sent["loss_masks"]] == [[1, 1, 1]]
    assert [mask.tolist() for mask in padded_sent["loss_masks"]] == [
        [1, 1, 1, 0, 0, 0, 0],
        [0],
    ]

    def row_loss(sent: dict, idx: int, lp: torch.Tensor) -> torch.Tensor:
        mask = torch.as_tensor(sent["loss_masks"][idx], dtype=lp.dtype)
        if loss_fn == "cross_entropy":
            obj = lp * sent["loss_weights"][idx]
        else:
            slp = sent["rollout_log_probs"][idx]
            adv = sent["advantages"][idx]
            if loss_fn == "importance_sampling":
                obj = torch.exp(lp - slp) * adv
            elif loss_fn == "ppo":
                ratio = torch.exp(lp - slp)
                obj = torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
            else:
                obj = lp * adv - 0.5 * 0.05 * (lp - slp) ** 2
        return -(obj * mask).sum()

    aligned_lp = torch.tensor(
        [-0.6, -1.0, -0.9, -2.5, -3.0, -4.0, -1.5], requires_grad=True
    )
    pad_lp = torch.tensor([-5.0], requires_grad=True)
    aligned_loss = row_loss(padded_sent, 0, aligned_lp)
    pad_loss = row_loss(padded_sent, 1, pad_lp)
    assert pad_loss.item() == 0.0
    (aligned_loss + pad_loss).backward()
    assert pad_lp.grad is not None and pad_lp.grad.item() == 0.0
    assert aligned_lp.grad is not None
    torch.testing.assert_close(aligned_lp.grad[3:], torch.zeros(4), rtol=0, atol=0)

    ref_lp = aligned_lp[:3].detach().clone().requires_grad_()
    ref_loss = row_loss(ref_sent, 0, ref_lp)
    ref_loss.backward()
    torch.testing.assert_close(aligned_loss, ref_loss, rtol=0, atol=0)
    torch.testing.assert_close(aligned_lp.grad[:3], ref_lp.grad, rtol=0, atol=0)


@pytest.mark.parametrize("seed", [None, 0, 42])
@pytest.mark.parametrize("checkpoint", [None, "/saved"])
def test_slot_seed_precedes_optimizer_and_never_overwrites_checkpoint(seed, checkpoint):
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run
    weights = {0: "default"}
    optimizer_weights = {}

    async def load(slot, rank, alpha, *, ckpt_path, load_optimizer, seed=None):
        if ckpt_path is not None:
            assert seed is None
            weights[slot] = "checkpoint"
        elif seed is not None:
            weights[slot] = seed
        optimizer_weights[slot] = weights[slot]

    runtime._bridge = SimpleNamespace(load_slot=load)
    runtime.load_slot(0, 8, 32, seed=seed, checkpoint=checkpoint)
    expected = "checkpoint" if checkpoint else "default" if seed is None else seed
    assert weights[0] == optimizer_weights[0] == expected


def test_seed_failure_invalidates_runtime_before_optimizer_creation():
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run

    async def load(*args, **kwargs):
        return {"error": "seed initialization failed"}

    runtime._bridge = SimpleNamespace(load_slot=load)
    with pytest.raises(BackendFailed, match="seed initialization failed"):
        runtime.load_slot(0, 8, 32, seed=42)
    with pytest.raises(BackendFailed, match="unavailable"):
        runtime.load_slot(0, 8, 32)


def _stub_module(monkeypatch, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child_name = name.rpartition(".")
    if parent_name:
        parent = sys.modules.get(parent_name) or _stub_module(monkeypatch, parent_name)
        setattr(parent, child_name, module)
    return module


def test_v020_publish_sampler_targets_rank_zero_only_and_fences_unreachable(
    monkeypatch,
):
    _stub_module(
        monkeypatch, "miles.backends.training_utils.checkpoint.adapter.parametrization"
    ).base_model_fingerprint = lambda config: "fp"
    _stub_module(monkeypatch, "miles.ray.placement_group").create_trainer_handles = None
    specs = _stub_module(monkeypatch, "miles.ray.specs.train")
    specs.ACTOR_ROLE = "actor"
    specs.TrainerSpec = type(
        "TrainerSpec", (), {"create": classmethod(lambda cls, c: c)}
    )
    specs.compute_trainer_configs = lambda args: []
    _stub_module(
        monkeypatch, "miles.ray.train.init_request"
    ).TrainerControllerInitRequest = None
    _stub_module(monkeypatch, "miles.ray.wiring").compute_backend_capability = None
    _stub_module(monkeypatch, "miles.utils.hf_utils.config").load_hf_config = (
        lambda path: SimpleNamespace(to_dict=dict)
    )
    _stub_module(
        monkeypatch, "miles.utils.lora.hf_lora_targets"
    ).get_hf_lora_targets = lambda config: ()

    v020_path = Path(__file__).parents[2] / "src/spindle/backends/miles_runtime/v020.py"
    spec = importlib.util.spec_from_file_location(
        "spindle.backends.miles_runtime._test_v020", v020_path
    )
    v020 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v020)

    rank0_calls: list[tuple[str, dict]] = []
    persist_calls: list[tuple[str, str, dict]] = []

    class FakeRayWorkerHandle:
        """Mirrors RayWorkerHandle.__getattr__: any unknown attr returns an async callable."""

        def __getattr__(self, name: str):
            async def rpc_call(*args, **kwargs):
                if name == "execute_slot_rank0":
                    rank0_calls.append((args[0], kwargs))
                    return None
                raise AssertionError(f"unexpected RPC {name!r}")

            return rpc_call

    async def fake_bridge_persist(snapshot_id: str, directory: str, **kwargs):
        persist_calls.append((snapshot_id, directory, kwargs))
        return directory

    trainer_handle = FakeRayWorkerHandle()
    bridge = v020.AdapterBridge(
        SimpleNamespace(
            trainer=trainer_handle,
            persist_slot_checkpoint=fake_bridge_persist,
        ),
        SimpleNamespace(
            hf_checkpoint="base",
            lora_type="canonical_lora",
            experts_shared_outer_loras=False,
        ),
    )

    asyncio.run(
        bridge.publish_sampler_snapshot(
            "cap-1", "tenant-a", 3, "/bulletin", "bulletin-vol", timeout=30.0
        )
    )
    assert rank0_calls == [
        (
            "publish_sampler_snapshot",
            {
                "timeout": 30.0,
                "capture_id": "cap-1",
                "model_id": "tenant-a",
                "publish_version": 3,
                "bulletin_root": "/bulletin",
                "bulletin_volume": "bulletin-vol",
            },
        )
    ]

    result = asyncio.run(
        bridge.persist_slot_checkpoint(
            "snap-1", "/checkpoints/s1", cross_node=True, timeout=60.0
        )
    )
    assert result == "/checkpoints/s1"
    assert persist_calls == [
        ("snap-1", "/checkpoints/s1", {"timeout": 60.0, "cross_node": True})
    ]

    # MilesRuntime.persist_slot_checkpoint and publish_sampler_snapshot fence on unreachable/timeout errors.
    class FakeUnreachableError(Exception):
        pass

    monkeypatch.setattr(
        miles_runtime, "_ACTOR_UNREACHABLE_ERRORS", (FakeUnreachableError,)
    )
    runtime = MilesRuntime.__new__(MilesRuntime)
    runtime._closed = False
    runtime._failure = None
    runtime._call = asyncio.run

    async def fail_persist(*args, **kwargs):
        raise FakeUnreachableError("worker died")

    async def timeout_publish(*args, **kwargs):
        raise TimeoutError("sampler publish timed out")

    runtime._bridge = SimpleNamespace(
        persist_slot_checkpoint=fail_persist,
        publish_sampler_snapshot=fail_persist,
    )
    with pytest.raises(BackendFailed, match="worker died"):
        runtime.persist_slot_checkpoint("snap-1", "/checkpoints/s1")
    assert isinstance(runtime._failure, FakeUnreachableError)

    runtime._failure = None
    with pytest.raises(BackendFailed, match="worker died"):
        runtime.publish_sampler_snapshot(
            capture_id="cap-1",
            model_id="tenant-a",
            publish_version=1,
            bulletin_root="/bulletin",
        )
    assert isinstance(runtime._failure, FakeUnreachableError)

    runtime._failure = None
    runtime._bridge = SimpleNamespace(publish_sampler_snapshot=timeout_publish)
    with pytest.raises(BackendFailed, match="timed out"):
        runtime.publish_sampler_snapshot(
            capture_id="cap-1",
            model_id="tenant-a",
            publish_version=1,
            bulletin_root="/bulletin",
        )
    assert isinstance(runtime._failure, TimeoutError)

    # Agreed persist errors (direct or wrapped via RayTaskError.cause) must not fence the shared runtime.
    class FakeAgreedPersistError(Exception):
        pass

    class FakeRayTaskError(Exception):
        def __init__(self, cause: Exception) -> None:
            super().__init__(str(cause))
            self.cause = cause

    monkeypatch.setattr(
        miles_runtime, "_AGREED_PERSIST_ERRORS", (FakeAgreedPersistError,)
    )
    runtime._failure = None

    async def fail_agreed(*args, **kwargs):
        raise FakeRayTaskError(FakeAgreedPersistError("target exists"))

    runtime._bridge = SimpleNamespace(persist_slot_checkpoint=fail_agreed)
    with pytest.raises(FakeRayTaskError, match="target exists"):
        runtime.persist_slot_checkpoint("snap-1", "/checkpoints/s1")
    assert runtime._failure is None
