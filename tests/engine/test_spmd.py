import asyncio
import os
import sys
import threading
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tinker import ForwardBackwardOutput, OptimStepResponse, TensorData

from spindle.backends import ForwardBatch, ModelSpec, SamplerPublication
from spindle.engine import DistributedExecutor, OperationKind
from spindle.engine.api import Command
from spindle.engine.operations import parse_model_spec, parse_operation_payload
from spindle.engine.spmd import initialize_distributed_runtime
from spindle.errors import BackendFailed


class RecordingBackend:
    def __init__(self) -> None:
        self.calls = []

    def accept_model(self, model_id, spec):
        self.calls.append(("accept", model_id, spec))

    def forward_backward(self, batch: ForwardBatch):
        self.calls.append(("forward_backward", batch))
        return tuple(
            ForwardBackwardOutput(
                loss_fn_output_type="TestLoss",
                loss_fn_outputs=[
                    {"logprobs": TensorData(data=[-1.0], dtype="float32")}
                ],
                metrics={"loss:mean": 1.0},
            )
            for _ in batch.items
        )

    def optim_step(self, model_ids, adam):
        self.calls.append(("optim_step", model_ids, adam))
        return tuple(
            OptimStepResponse(metrics={"grad_norm:mean": 0.5}) for _ in model_ids
        )

    def capture_checkpoint(
        self,
        model_id,
        snapshot_id,
        *,
        destination,
        include_optimizer,
    ):
        self.calls.append(
            (
                "capture_checkpoint",
                model_id,
                snapshot_id,
                destination,
                include_optimizer,
            )
        )

    def persist_checkpoint(self, snapshot_id, destination, *, overwrite=False):
        self.calls.append(("persist_checkpoint", snapshot_id, destination, overwrite))
        return f"/checkpoints/{destination}"

    def load_checkpoint(
        self,
        model_id,
        uri,
        *,
        restore_optimizer=False,
    ):
        self.calls.append(
            (
                "load_checkpoint",
                model_id,
                uri,
                restore_optimizer,
            )
        )

    def capture_sampler_snapshot(self, model_id, capture_id, requested_version):
        self.calls.append(
            ("capture_sampler_snapshot", model_id, capture_id, requested_version)
        )
        return SamplerPublication(
            publish_version=requested_version,
            base_model="Qwen/Qwen3-4B",
            optimizer_step=1,
        )

    def publish_sampler_snapshot(self, capture_id):
        self.calls.append(("publish_sampler_snapshot", capture_id))

    def unload_model(self, model_id):
        self.calls.append(("unload", model_id))

    def close(self):
        self.calls.append(("close",))


def test_distributed_executor_normalizes_and_dispatches_lifecycle() -> None:
    async def run() -> None:
        backend = RecordingBackend()
        executor = DistributedExecutor(backend)

        await executor.accept_model(
            "model-a",
            parse_model_spec(
                {
                    "base_model": "Qwen/Qwen3-4B",
                    "parameterization": {"type": "lora"},
                    "lora_config": {"rank": 16, "seed": 7, "alpha": 32},
                }
            ),
        )
        spec = backend.calls[-1][2]
        assert spec == ModelSpec(
            base_model="Qwen/Qwen3-4B",
            parameterization="lora",
            lora_config=spec.lora_config,
        )
        assert spec.lora_config.rank == 16
        assert spec.lora_config.seed == 7

        forward = await executor.execute(
            "model-a",
            OperationKind.FORWARD_BACKWARD,
            parse_operation_payload(
                OperationKind.FORWARD_BACKWARD,
                {
                    "data": [
                        {
                            "model_input": {"chunks": [{"tokens": [1, 2, 3]}]},
                            "loss_fn_inputs": {
                                "target_tokens": [2, 3, 4],
                                "weights": [1.0, 1.0, 1.0],
                            },
                        },
                    ],
                    "loss_fn": "cross_entropy",
                },
            ),
        )
        assert forward["loss_fn_output_type"] == "TestLoss"
        batch = backend.calls[-1][1]
        assert batch.items[0].data[0].model_input.to_ints() == [1, 2, 3]
        assert batch.forward_only is False

        optim = await executor.execute(
            "model-a",
            OperationKind.OPTIM_STEP,
            parse_operation_payload(
                OperationKind.OPTIM_STEP,
                {"adam_params": {"learning_rate": 1e-4}},
            ),
        )
        assert optim == {"metrics": {"grad_norm:mean": 0.5}}

        checkpoint_payload = parse_operation_payload(
            OperationKind.SAVE_WEIGHTS,
            {"name": "smoke"},
        )
        checkpoint = await executor.capture_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS,
            checkpoint_payload,
        )
        saved = await executor.persist_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS,
            checkpoint_payload,
            checkpoint,
        )
        assert saved == {"path": "/checkpoints/smoke", "type": "save_weights"}
        captured, persisted = backend.calls[-2:]
        assert captured[:2] == ("capture_checkpoint", "model-a")
        assert captured[3:] == ("smoke", True)
        assert persisted == (
            "persist_checkpoint",
            captured[2],
            "smoke",
            False,
        )

        loaded = await executor.execute(
            "model-a",
            OperationKind.LOAD_WEIGHTS,
            parse_operation_payload(
                OperationKind.LOAD_WEIGHTS,
                {"path": saved["path"], "optimizer": True},
            ),
        )
        assert loaded == {"path": "/checkpoints/smoke", "type": "load_weights"}
        assert backend.calls[-1] == (
            "load_checkpoint",
            "model-a",
            "/checkpoints/smoke",
            True,
        )

        sampler_payload = parse_operation_payload(
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
            {"publish_version": 9},
        )
        capture = await executor.capture_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
            sampler_payload,
        )
        published = await executor.persist_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
            sampler_payload,
            capture,
        )
        assert published["publish_version"] == 9

        await executor.unload_model("model-a")
        await executor.close()
        await executor.close()
        assert backend.calls[-2:] == [("unload", "model-a"), ("close",)]

    asyncio.run(run())


def test_standard_checkpoint_parser_preserves_optimizer_semantics() -> None:
    loaded = parse_operation_payload(
        OperationKind.LOAD_WEIGHTS,
        {"path": "/checkpoint", "optimizer": True},
    )
    assert loaded.restore_optimizer is True

    saved = parse_operation_payload(OperationKind.SAVE_WEIGHTS, {})
    assert saved.include_optimizer is True


def test_model_spec_rejects_mismatched_parameterization() -> None:
    with pytest.raises(ValueError, match="lora_config must be absent"):
        parse_model_spec(
            {
                "base_model": "Qwen/Qwen3-4B",
                "parameterization": {"type": "full"},
                "lora_config": {"rank": 8},
            }
        )


def test_distributed_executor_batches_compatible_forward_backward() -> None:
    async def run() -> None:
        backend = RecordingBackend()
        executor = DistributedExecutor(backend)
        payload = parse_operation_payload(
            OperationKind.FORWARD_BACKWARD,
            {
                "data": [
                    {
                        "model_input": {"chunks": [{"tokens": [1, 2]}]},
                        "loss_fn_inputs": {
                            "target_tokens": [2, 3],
                            "weights": [1.0, 1.0],
                        },
                    },
                ],
                "loss_fn": "cross_entropy",
            },
        )

        outputs = await executor.execute_forward_backward_batch(
            (
                Command("model-a", OperationKind.FORWARD_BACKWARD, payload),
                Command("model-b", OperationKind.FORWARD_BACKWARD, payload),
                Command("model-a", OperationKind.FORWARD_BACKWARD, payload),
            )
        )

        batch = backend.calls[-1][1]
        assert [item.model_id for item in batch.items] == [
            "model-a",
            "model-b",
            "model-a",
        ]
        assert len(outputs) == 3

    asyncio.run(run())


def test_checkpoint_handles_are_unique_across_models() -> None:
    async def run() -> None:
        executor = DistributedExecutor(RecordingBackend())

        first = await executor.capture_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS,
            parse_operation_payload(
                OperationKind.SAVE_WEIGHTS,
                {"name": "step-1"},
            ),
        )
        second = await executor.capture_snapshot(
            "model-b",
            OperationKind.SAVE_WEIGHTS,
            parse_operation_payload(
                OperationKind.SAVE_WEIGHTS,
                {"name": "step-1"},
            ),
        )

        assert first["snapshot_id"] != second["snapshot_id"]
        assert first["destination"] == second["destination"] == "step-1"

    asyncio.run(run())


def test_checkpoint_persist_failure_is_returned() -> None:
    class ExistingCheckpointBackend(RecordingBackend):
        def persist_checkpoint(self, snapshot_id, destination, *, overwrite=False):
            self.calls.append(
                ("persist_checkpoint", snapshot_id, destination, overwrite)
            )
            raise FileExistsError(destination)

    async def run() -> None:
        backend = ExistingCheckpointBackend()
        executor = DistributedExecutor(backend)
        payload = parse_operation_payload(
            OperationKind.SAVE_WEIGHTS,
            {"name": "step-1"},
        )
        snapshot = await executor.capture_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS,
            payload,
        )

        with pytest.raises(FileExistsError, match="step-1"):
            await executor.persist_snapshot(
                "model-a",
                OperationKind.SAVE_WEIGHTS,
                payload,
                snapshot,
            )

        assert backend.calls[-1][0] == "persist_checkpoint"

    asyncio.run(run())


@pytest.mark.parametrize("rank_zero_only", [False, True])
def test_initializes_distributed_runtime_from_environment(
    monkeypatch: pytest.MonkeyPatch, rank_zero_only: bool
) -> None:
    calls = []
    distributed = ModuleType("torch.distributed")
    distributed.init_process_group = lambda **kwargs: calls.append(("init", kwargs))
    distributed.new_group = lambda **kwargs: calls.append(("group", kwargs)) or "gloo"
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(set_device=lambda rank: calls.append(("device", rank)))
    torch.distributed = distributed
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "2")

    if rank_zero_only:
        groups = initialize_distributed_runtime(distributed_persistence=False)
        assert groups == ("gloo", None, None)
    else:
        assert initialize_distributed_runtime() == ("gloo", "gloo", "gloo")
    assert calls[0] == ("device", 3)
    # Compute collectives retain their own timeout policy.
    assert calls[1] == ("init", {"backend": "nccl", "world_size": 2, "rank": 1})
    assert len(calls[2:]) == (1 if rank_zero_only else 3)
    for kind, options in calls[2:]:
        assert kind == "group"
        assert options["backend"] == "gloo"
        # Idle command/checkpoint/sampler waits must outlive a trainer, rather
        # than inheriting Gloo's 30-minute default.
        assert options["timeout"] > timedelta(hours=24)


def _check_snapshot_ranks(rank: int, rendezvous: str) -> None:
    # The subprocess starts only when the test host has Torch.
    import torch.distributed as dist

    async def save(executor: DistributedExecutor) -> None:
        writes = []
        for kind, fields in (
            (OperationKind.SAVE_WEIGHTS, {"name": "step-1"}),
            (OperationKind.SAVE_WEIGHTS_FOR_SAMPLER, {"publish_version": 1}),
        ):
            payload = parse_operation_payload(kind, fields)
            capture = await executor.capture_snapshot("model-a", kind, payload)
            writes.append(executor.persist_snapshot("model-a", kind, payload, capture))
        await asyncio.gather(*writes)
        await executor.close()

    timeout = timedelta(seconds=30)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timeout
    )
    try:
        for distributed in (True, False):
            backend = RecordingBackend()
            executor = DistributedExecutor(
                backend,
                command_group=dist.group.WORLD,
                checkpoint_persistence_group=dist.new_group(timeout=timeout)
                if distributed
                else None,
                sampler_persistence_group=dist.new_group(timeout=timeout)
                if distributed
                else None,
            )
            if rank == 0:
                asyncio.run(save(executor))
            else:
                executor.run_follower_loop()

            methods = [call[0] for call in backend.calls]
            assert methods[:2] == ["capture_checkpoint", "capture_sampler_snapshot"]
            writes = ["persist_checkpoint", "publish_sampler_snapshot"]
            assert sorted(methods[2:-1]) == (writes if distributed or rank == 0 else [])
            assert methods[-1] == "close"
    finally:
        dist.destroy_process_group()


def test_snapshot_capture_persistence_and_shutdown_across_ranks(tmp_path: Path) -> None:
    mp = pytest.importorskip("torch.multiprocessing")
    mp.spawn(
        _check_snapshot_ranks, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )


def test_initializes_single_process_runtime_without_launcher_env(
    monkeypatch,
) -> None:
    calls = []
    distributed = ModuleType("torch.distributed")
    distributed.init_process_group = lambda **kwargs: calls.append(kwargs)
    distributed.new_group = lambda **kwargs: pytest.fail("single rank needs no group")
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(set_device=lambda rank: calls.append(rank))
    torch.distributed = distributed
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)

    assert initialize_distributed_runtime() == (None, None, None)

    assert calls == [0, {"backend": "nccl", "world_size": 1, "rank": 0}]
    assert os.environ["LOCAL_RANK"] == "0"
    assert os.environ["MASTER_ADDR"] == "127.0.0.1"
    assert os.environ["MASTER_PORT"] == "29541"


@pytest.mark.parametrize("fatal", [False, True])
def test_distributed_dispatch_reports_remote_rank_errors(
    monkeypatch: pytest.MonkeyPatch, fatal: bool
) -> None:
    name = "BackendFailed" if fatal else "ValueError"
    calls = []
    rank = [0]
    distributed = ModuleType("torch.distributed")
    distributed.broadcast_object_list = lambda value, **kwargs: calls.append(
        ("broadcast", value, kwargs)
    )
    distributed.get_rank = lambda **kwargs: rank[0]
    distributed.get_world_size = lambda **kwargs: 2

    def gather(errors, local_error, **kwargs):
        calls.append(("gather", local_error, kwargs))
        errors[:] = [local_error, (fatal, f"{name}: remote boom")]

    distributed.all_gather_object = gather
    torch = ModuleType("torch")
    torch.distributed = distributed
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    executor = DistributedExecutor(RecordingBackend(), command_group="commands")

    with pytest.raises(
        BackendFailed if fatal else RuntimeError, match=f"rank 1: {name}: remote boom"
    ):
        executor._dispatch("commands", "unload_model", ("model-a",))

    assert calls[0] == (
        "broadcast",
        [("unload_model", ("model-a",), {})],
        {"src": 0, "group": "commands"},
    )
    assert calls[1] == ("gather", None, {"group": "commands"})

    rank[0] = 1
    calls.clear()
    executor._dispatch("commands", "unload_model", ("model-a",))
    assert calls == [("gather", None, {"group": "commands"})]


def test_persistence_does_not_block_command_lane() -> None:
    async def run() -> None:
        started = threading.Event()
        release = threading.Event()

        class SlowPersistenceBackend(RecordingBackend):
            def persist_checkpoint(self, snapshot_id, destination, *, overwrite=False):
                started.set()
                if not release.wait(1.0):
                    raise TimeoutError("test did not release persistence")
                return super().persist_checkpoint(
                    snapshot_id,
                    destination,
                    overwrite=overwrite,
                )

        executor = DistributedExecutor(SlowPersistenceBackend())
        checkpoint_payload = parse_operation_payload(
            OperationKind.SAVE_WEIGHTS,
            {"name": "snapshot-1"},
        )
        snapshot = await executor.capture_snapshot(
            "model-a",
            OperationKind.SAVE_WEIGHTS,
            checkpoint_payload,
        )
        persisting = asyncio.create_task(
            executor.persist_snapshot(
                "model-a",
                OperationKind.SAVE_WEIGHTS,
                checkpoint_payload,
                snapshot,
            )
        )
        assert await asyncio.to_thread(started.wait, 1.0)

        forward = await asyncio.wait_for(
            executor.execute(
                "model-a",
                OperationKind.FORWARD,
                parse_operation_payload(
                    OperationKind.FORWARD,
                    {
                        "data": [
                            {
                                "model_input": {"chunks": [{"tokens": [1]}]},
                                "loss_fn_inputs": {
                                    "target_tokens": [1],
                                    "weights": [1.0],
                                },
                            },
                        ],
                        "loss_fn": "cross_entropy",
                    },
                ),
            ),
            0.5,
        )
        assert forward["loss_fn_output_type"] == "TestLoss"

        release.set()
        assert (await persisting)["path"] == "/checkpoints/snapshot-1"

    asyncio.run(run())


def test_parse_forward_backward_accepts_spindle_loss_fns() -> None:
    datum = {
        "model_input": {"chunks": [{"tokens": [1, 2]}]},
        "loss_fn_inputs": {
            "target_tokens": [2, 3],
            "logprobs": [-0.5, -0.5],
            "advantages": [1.0, -1.0],
        },
    }
    payload = parse_operation_payload(
        OperationKind.FORWARD_BACKWARD,
        {"data": [datum], "loss_fn": "dppo", "loss_fn_config": {"tv_threshold": 0.2}},
    )
    assert payload.loss_fn == "dppo"
    assert payload.loss_fn_config == {"tv_threshold": 0.2}
    with pytest.raises(ValueError, match="loss_fn"):
        parse_operation_payload(
            OperationKind.FORWARD_BACKWARD,
            {"data": [datum], "loss_fn": "nope"},
        )


def test_rank0_sampler_persistence_runs_concurrently_without_group() -> None:
    entered = threading.Barrier(2, timeout=2.0)
    published: list[str] = []

    class ParallelSamplerBackend(RecordingBackend):
        def publish_sampler_snapshot(self, capture_id: str) -> None:
            entered.wait()
            published.append(capture_id)

    executor = DistributedExecutor(ParallelSamplerBackend(), command_group="commands")

    async def run() -> None:
        payload = parse_operation_payload(
            OperationKind.SAVE_WEIGHTS_FOR_SAMPLER, {"publish_version": 1}
        )
        r1, r2 = await asyncio.gather(
            executor.persist_snapshot(
                "model-a",
                OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
                payload,
                {"capture_id": "cap-1", "publication": {"version": 1}},
            ),
            executor.persist_snapshot(
                "model-b",
                OperationKind.SAVE_WEIGHTS_FOR_SAMPLER,
                payload,
                {"capture_id": "cap-2", "publication": {"version": 2}},
            ),
        )
        assert r1 == {"version": 1}
        assert r2 == {"version": 2}
        assert set(published) == {"cap-1", "cap-2"}

    asyncio.run(run())
