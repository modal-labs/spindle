import asyncio
from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tinker import Datum, ModelInput, TensorData

from spindle.backends import ForwardBatch, ForwardItem
from spindle.backends.miles_runtime import runtime as miles_runtime
from spindle.backends.miles_runtime.data import pad_slot_rows, prepare_batch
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
from spindle.errors import BackendFailed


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
    [(True, "bshd", [False]), (True, "thd", [True]), (False, "bshd", [False])],
)
def test_allgather_cp_guard_is_skipped_only_for_bshd(allgather_cp, qkv_format, seen):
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
