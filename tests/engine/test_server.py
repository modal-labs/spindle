import asyncio
import json

import pytest

from spindle.engine import Engine, FutureState, FutureStatus, OperationKind
from spindle.engine.server import Operation
from spindle.errors import (
    EngineSaturated,
    RecordNotFound,
    SequenceConflict,
    TrainerOutOfMemory,
)
from spindle.proto.responses import EncodedResult, encode_forward_backward_exact
from tests.support import EchoExecutor


def test_parallel_sampler_persistence_backpressure_keeps_training_ready() -> None:
    async def run():
        started = {model: asyncio.Event() for model in ["a", "b", "c"]}
        release = {model: asyncio.Event() for model in started}
        captures = []

        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, kind, payload):
                captures.append(model_id)
                return {"model_id": model_id}

            async def persist_snapshot(self, model_id, kind, payload, capture):
                assert capture["model_id"] == model_id
                started[model_id].set()
                await release[model_id].wait()
                return {"publish_version": payload.publish_version}

        server = Engine(Executor(), sampler_persistence_concurrency=2)
        for model in ["a", "b", "c", "d"]:
            await server.accept_model(model, {})
        saves = {}
        for model in started:
            saves[model] = await server.save_weights_for_sampler(
                {"model_id": model, "seq_id": 1, "publish_version": 1}
            )
        await asyncio.wait_for(
            asyncio.gather(started["a"].wait(), started["b"].wait()), 1
        )
        train = await forward_backward(server, 1, model_id="d")
        assert (
            await server.retrieve_future(train, timeout=1)
        ).status == FutureStatus.COMPLETE
        assert captures == ["a", "b"]
        assert not started["c"].is_set()
        release["a"].set()
        await asyncio.wait_for(started["c"].wait(), 1)
        assert not release["b"].is_set()
        closing = asyncio.create_task(server.close())
        await asyncio.sleep(0)
        assert not closing.done()
        release["b"].set()
        release["c"].set()
        await asyncio.wait_for(closing, 1)
        assert not server._sampler_inflight

    asyncio.run(run())


def test_parallel_sampler_publications_preserve_per_client_order() -> None:
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()
        captures = []

        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, kind, payload):
                captures.append(payload.publish_version)
                return payload.publish_version

            async def persist_snapshot(self, model_id, kind, payload, capture):
                if capture == 1:
                    started.set()
                    await release.wait()
                return {"publish_version": capture}

        server = Engine(Executor(), sampler_persistence_concurrency=2)
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})
        first = await server.save_weights_for_sampler(
            {"model_id": "model-a", "seq_id": 1, "publish_version": 1}
        )
        await asyncio.wait_for(started.wait(), 1)
        train = await forward_backward(server, 2)
        second = await server.save_weights_for_sampler(
            {"model_id": "model-a", "seq_id": 3, "publish_version": 2}
        )
        other = await forward_backward(server, 1, model_id="model-b")
        assert (
            await server.retrieve_future(train, timeout=1)
        ).status == FutureStatus.COMPLETE
        assert (
            await server.retrieve_future(other, timeout=1)
        ).status == FutureStatus.COMPLETE
        assert captures == [1]
        release.set()
        assert (
            await server.retrieve_future(first, timeout=1)
        ).status == FutureStatus.COMPLETE
        assert (await server.retrieve_future(second, timeout=1)).result == {
            "publish_version": 2
        }
        assert captures == [1, 2]
        await server.close()

    asyncio.run(run())


@pytest.mark.parametrize("failure_phase", ["capture", "persist"])
def test_parallel_sampler_failure_releases_capacity(failure_phase) -> None:
    async def run():
        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, kind, payload):
                if failure_phase == "capture" and payload.publish_version == 1:
                    raise RuntimeError("capture failed")
                return payload.publish_version

            async def persist_snapshot(self, model_id, kind, payload, capture):
                if failure_phase == "persist" and capture == 1:
                    raise RuntimeError("persist failed")
                return {"publish_version": capture}

        server = Engine(Executor(), sampler_persistence_concurrency=2)
        await server.accept_model("model-a", {})
        first = await server.save_weights_for_sampler(
            {"model_id": "model-a", "seq_id": 1, "publish_version": 1}
        )
        second = await server.save_weights_for_sampler(
            {"model_id": "model-a", "seq_id": 2, "publish_version": 2}
        )
        assert (
            await server.retrieve_future(first, timeout=1)
        ).status == FutureStatus.FAILED
        assert (await server.retrieve_future(second, timeout=1)).result == {
            "publish_version": 2
        }
        assert not server._sampler_inflight
        await server.close()

    asyncio.run(run())


async def forward_backward(
    server: Engine,
    seq_id: int,
    data: object = None,
    model_id: str = "model-a",
) -> str:
    tokens = list(data if data is not None else [seq_id])
    body = json.dumps(
        {
            "model_id": model_id,
            "seq_id": seq_id,
            "forward_backward_input": {
                "data": [
                    {
                        "model_input": {"chunks": [{"tokens": tokens}]},
                        "loss_fn_inputs": {},
                    }
                ],
                "loss_fn": "cross_entropy",
            },
        }
    ).encode()
    return await server.forward_backward(body, "application/json")


async def forward(server: Engine, seq_id: int, model_id: str = "model-a") -> str:
    return await server.forward(
        {
            "model_id": model_id,
            "seq_id": seq_id,
            "forward_input": {
                "data": [
                    {
                        "model_input": {"chunks": [{"tokens": [seq_id]}]},
                        "loss_fn_inputs": {},
                    }
                ],
                "loss_fn": "cross_entropy",
            },
        }
    )


def test_capacity_and_idempotent_accept() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor(), max_models=1)
        assert await server.accept_model("model-a", {"rank": 8})
        assert await server.model_ids() == ("model-a",)
        assert await server.accept_model("model-a", {"rank": 8})
        assert not await server.accept_model("model-b", {"rank": 8})
        await server.unload_model("model-a")
        assert await server.model_ids() == ()

    asyncio.run(run())


def test_accept_loads_checkpoint_before_model_is_ready() -> None:
    async def run() -> None:
        calls = []

        class RecordingExecutor(EchoExecutor):
            async def accept_model(self, model_id, spec):
                calls.append(("accept", model_id))

            async def execute(self, model_id, kind, payload):
                calls.append((kind.value, model_id, payload))
                return await super().execute(model_id, kind, payload)

        server = Engine(RecordingExecutor())
        accepted = await server.accept_model(
            "session:train:0",
            {
                "checkpoint": {
                    "uri": "/checkpoints/snapshot",
                    "restore_optimizer": True,
                }
            },
        )

        assert accepted
        assert calls[0] == ("accept", "session:train:0")
        assert calls[1][0:2] == ("load_weights", "session:train:0")
        assert calls[1][2].uri == "/checkpoints/snapshot"
        assert calls[1][2].restore_optimizer
        request_id = await server.optim_step(
            {"model_id": "session:train:0", "seq_id": 1, "adam_params": {}}
        )
        assert (await server.retrieve_future(request_id, timeout=1)).status == (
            FutureStatus.COMPLETE
        )

    asyncio.run(run())


def test_accept_reports_checkpoint_load_failure() -> None:
    async def run() -> None:
        unloaded = []

        class FailingExecutor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                if kind == OperationKind.LOAD_WEIGHTS:
                    raise FileNotFoundError(payload.uri)
                return await super().execute(model_id, kind, payload)

            async def unload_model(self, model_id):
                unloaded.append(model_id)

        server = Engine(FailingExecutor())
        with pytest.raises(ValueError, match="accept model: /missing"):
            await server.accept_model(
                "session:train:0",
                {"checkpoint": {"uri": "/missing"}},
            )
        assert await server.model_ids() == ()
        assert unloaded == ["session:train:0"]

    asyncio.run(run())


def test_executes_in_order_across_gaps() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        assert await forward_backward(server, 2) == "model-a:2"
        assert (
            await server.retrieve_future("model-a:2", timeout=0.05)
        ).status == FutureStatus.PENDING
        await forward_backward(server, 1)
        assert (
            await server.retrieve_future("model-a:1", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        assert (
            await server.retrieve_future("model-a:2", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        assert await server.retrieve_future("model-a:3") is None
        await server.close()

    asyncio.run(run())


def test_skip_sequence_advances_across_rejected_operation() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        await forward_backward(server, 2)
        request_id = await server.skip_sequence("model-a", 1, "invalid request")
        assert request_id == "model-a:1"
        skipped = await server.retrieve_future(request_id, timeout=1.0)
        assert skipped.status == FutureStatus.FAILED
        assert skipped.error == "invalid request"
        assert (
            await server.retrieve_future("model-a:2", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        await server.close()

    asyncio.run(run())


def test_retrieve_blocks_until_completion() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        await forward_backward(server, 2)

        waiter = asyncio.create_task(server.retrieve_future("model-a:2", timeout=5.0))
        await asyncio.sleep(0.01)
        await forward_backward(server, 1)
        assert (await waiter).status == FutureStatus.COMPLETE
        await server.close()

    asyncio.run(run())


def test_deduplicates_and_detects_conflicts() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        first = await forward_backward(server, 1)
        assert await forward_backward(server, 1) == first
        assert (
            await server.retrieve_future("model-a:1", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        with pytest.raises(SequenceConflict):
            await forward_backward(server, 1, data=[999])
        with pytest.raises(RecordNotFound):
            await forward_backward(server, 1, model_id="model-b")
        with pytest.raises(ValueError):
            await server.optim_step({"adam_params": {}})
        await server.close()

    asyncio.run(run())


def test_forward_flattens_input_envelope() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        request_id = await server.forward(
            {
                "model_id": "model-a",
                "seq_id": 1,
                "forward_input": {
                    "data": [
                        {
                            "model_input": {"chunks": [{"tokens": [1]}]},
                            "loss_fn_inputs": {},
                        }
                    ],
                    "loss_fn": "cross_entropy",
                },
            }
        )
        state = await server.retrieve_future(request_id, timeout=1.0)
        assert state.status == FutureStatus.COMPLETE
        assert state.result == {
            "model_id": "model-a",
            "kind": "forward",
            "payload": {
                "data": [
                    {
                        "loss_fn_inputs": {},
                        "model_input": {"chunks": [{"tokens": [1]}]},
                    }
                ],
                "loss_fn": "cross_entropy",
            },
        }
        await server.close()

    asyncio.run(run())


def test_operations_share_one_sequence_per_model() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        await forward_backward(server, 1)
        request_id = await server.optim_step(
            {"model_id": "model-a", "seq_id": 2, "adam_params": {"learning_rate": 1e-4}}
        )
        state = await server.retrieve_future(request_id, timeout=1.0)
        assert state.status == FutureStatus.COMPLETE
        assert state.result == {
            "model_id": "model-a",
            "kind": "optim_step",
            "payload": {"adam_params": {}},
        }
        await server.close()

    asyncio.run(run())


def test_optim_step_rejects_non_adam_optimizer_params() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        with pytest.raises(ValueError, match="optimizer family dimuon"):
            await server.optim_step(
                {
                    "model_id": "model-a",
                    "seq_id": 1,
                    "optimizer_params": {"type": "dimuon", "learning_rate": 1e-3},
                }
            )
        request_id = await server.optim_step(
            {"model_id": "model-a", "seq_id": 1, "adam_params": {}}
        )
        state = await server.retrieve_future(request_id, timeout=1.0)
        assert state.status == FutureStatus.COMPLETE
        await server.close()

    asyncio.run(run())


@pytest.mark.parametrize("name", ("", "../other", "/tmp/checkpoint", "nested/name"))
def test_save_weights_rejects_paths_outside_model_directory(name: str) -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        with pytest.raises(ValueError, match="single path component"):
            await server.save_weights(
                {"model_id": "model-a", "seq_id": 1, "path": name}
            )

    asyncio.run(run())


def test_draining_refuses_new_work() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        server.draining = True
        assert not await server.accept_model("model-b", {})
        with pytest.raises(EngineSaturated):
            await forward_backward(server, 1)

    asyncio.run(run())


def test_unload_drops_model_futures() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        await forward_backward(server, 2)
        await server.unload_model("model-a")
        assert await server.retrieve_future("model-a:2") is None
        await server.close()

    asyncio.run(run())


def test_unload_runs_after_active_operation_and_drops_queued_work() -> None:
    async def run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        class BlockingExecutor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                calls.append(("execute", payload.data[0].model_input.to_ints()))
                started.set()
                await release.wait()
                return await super().execute(model_id, kind, payload)

            async def unload_model(self, model_id):
                calls.append(("unload", model_id))

        server = Engine(BlockingExecutor())
        await server.accept_model("model-a", {})
        await forward_backward(server, 1)
        await started.wait()
        await forward_backward(server, 2)

        unloading = asyncio.create_task(server.unload_model("model-a"))
        await asyncio.sleep(0)
        with pytest.raises(RecordNotFound):
            await forward_backward(server, 3)

        release.set()
        await unloading

        assert calls == [("execute", [1]), ("unload", "model-a")]
        assert await server.retrieve_future("model-a:1") is None
        assert await server.retrieve_future("model-a:2") is None
        assert await server.model_ids() == ()
        await server.close()

    asyncio.run(run())


def test_executor_errors_fail_the_future() -> None:
    async def run() -> None:
        class FailingExecutor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                raise RuntimeError("boom")

        server = Engine(FailingExecutor())
        await server.accept_model("model-a", {})
        await forward_backward(server, 1)
        state = await server.retrieve_future("model-a:1", timeout=1.0)
        assert state.status == FutureStatus.FAILED
        assert state.error == "RuntimeError: boom"
        await server.close()

    asyncio.run(run())


def test_oldest_results_evicted_beyond_cap() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor(), max_results=1, result_retention_s=0.0)
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})
        await forward_backward(server, 1, model_id="model-b")
        await forward_backward(server, 1)
        assert (
            await server.retrieve_future("model-a:1", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        await forward_backward(server, 2)
        assert (
            await server.retrieve_future("model-a:2", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        assert await server.retrieve_future("model-a:1") is None
        with pytest.raises(SequenceConflict):
            await forward_backward(server, 1)
        assert (
            await server.retrieve_future("model-b:1", timeout=1.0)
        ).status == FutureStatus.COMPLETE
        await server.close()

    asyncio.run(run())


def test_retrieved_results_are_eagerly_evicted_past_the_cap() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor(), max_results=1, result_retention_s=0.0)
        await server.accept_model("model-a", {})
        await forward_backward(server, 1)
        await forward_backward(server, 2)
        await forward_backward(server, 3)
        for seq in (1, 2, 3):
            state = await server.retrieve_future(f"model-a:{seq}", timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        model = server._models["model-a"]
        assert len(model.done) <= 1
        assert all(f"model-a:{seq}" not in server._futures for seq in (1, 2))
        assert "model-a:3" in server._futures
        assert await server.retrieve_future("model-a:1") is None
        await server.close()

    asyncio.run(run())


def test_retrieved_results_survive_the_cap_within_the_retention_window() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor(), max_results=1, result_retention_s=3600.0)
        await server.accept_model("model-a", {})
        for seq in (1, 2, 3):
            await forward_backward(server, seq)
            state = await server.retrieve_future(f"model-a:{seq}", timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        for seq in (1, 2, 3):
            replay = await server.retrieve_future(f"model-a:{seq}")
            assert replay is not None
            assert replay.status == FutureStatus.COMPLETE
        await server.close()

    asyncio.run(run())


def test_negative_result_retention_is_rejected() -> None:
    with pytest.raises(ValueError):
        Engine(EchoExecutor(), result_retention_s=-1.0)


def test_duplicate_accept_waits_for_registration() -> None:
    async def run() -> None:
        release = asyncio.Event()

        class SlowAcceptExecutor(EchoExecutor):
            registered = False

            async def accept_model(self, model_id: str, spec: object) -> None:
                await release.wait()
                self.registered = True

        executor = SlowAcceptExecutor()
        server = Engine(executor)
        first = asyncio.create_task(server.accept_model("model-a", {}))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(server.accept_model("model-a", {}))
        await asyncio.sleep(0.01)
        assert not second.done()
        release.set()
        assert await first
        assert await second
        assert executor.registered

    asyncio.run(run())


def test_accept_runs_after_active_operation() -> None:
    async def run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        class BlockingExecutor(EchoExecutor):
            async def accept_model(self, model_id, spec):
                calls.append(("accept", model_id))

            async def execute(self, model_id, kind, payload):
                calls.append(("execute", model_id))
                started.set()
                await release.wait()
                return await super().execute(model_id, kind, payload)

        server = Engine(BlockingExecutor())
        await server.accept_model("model-a", {})
        calls.clear()
        await forward_backward(server, 1)
        await started.wait()

        accepting = asyncio.create_task(server.accept_model("model-b", {}))
        await asyncio.sleep(0)
        assert calls == [("execute", "model-a")]

        release.set()
        assert await accepting
        assert calls == [("execute", "model-a"), ("accept", "model-b")]
        await server.close()

    asyncio.run(run())


def test_builder_interleaves_models() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor())
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})
        await forward_backward(server, 1, model_id="model-a")
        await forward_backward(server, 1, model_id="model-b")
        for request_id in ("model-a:1", "model-b:1"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        await server.close()

    asyncio.run(run())


def test_batches_compatible_forward_backward_across_models() -> None:
    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        class RecordingExecutor(EchoExecutor):
            def __init__(self) -> None:
                self.batches = []

            async def execute(self, model_id, kind, payload):
                started.set()
                await release.wait()
                return await super().execute(model_id, kind, payload)

            async def execute_forward_backward_batch(self, executions):
                self.batches.append(executions)
                return await super().execute_forward_backward_batch(executions)

        executor = RecordingExecutor()
        server = Engine(executor)
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})
        # Hold an earlier operation so both requests are admitted before dispatch.
        # Concurrent submissions alone need not finish decoding at the same time.
        await server.optim_step({"model_id": "model-a", "seq_id": 1, "adam_params": {}})
        await started.wait()
        await asyncio.gather(
            forward_backward(server, 2, model_id="model-a"),
            forward_backward(server, 1, model_id="model-b"),
        )

        release.set()
        for request_id in ("model-a:2", "model-b:1"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        assert [[item.model_id for item in batch] for batch in executor.batches] == [
            ["model-b", "model-a"]
        ]
        await server.close()

    asyncio.run(run())


def test_batches_forward_separately_from_forward_backward() -> None:
    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        class RecordingExecutor(EchoExecutor):
            def __init__(self) -> None:
                self.batches = []

            async def execute(self, model_id, kind, payload):
                if kind == OperationKind.OPTIM_STEP:
                    started.set()
                    await release.wait()
                return await super().execute(model_id, kind, payload)

            async def execute_forward_backward_batch(self, executions):
                self.batches.append(
                    [(item.model_id, item.kind.value) for item in executions]
                )
                return await super().execute_forward_backward_batch(executions)

        executor = RecordingExecutor()
        server = Engine(executor)
        for model_id in ("model-a", "model-b", "model-c"):
            await server.accept_model(model_id, {})
        await server.optim_step({"model_id": "model-c", "seq_id": 1, "adam_params": {}})
        await started.wait()
        await forward(server, 1, model_id="model-a")
        await forward(server, 1, model_id="model-b")
        await forward_backward(server, 2, model_id="model-c")

        release.set()
        for request_id in ("model-a:1", "model-b:1", "model-c:2"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        assert executor.batches == [
            [("model-a", "forward"), ("model-b", "forward")],
            [("model-c", "forward_backward")],
        ]
        await server.close()

    asyncio.run(run())


def test_failed_forward_batch_retries_each_forward_alone() -> None:
    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()

        class FailingExecutor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                if kind == OperationKind.OPTIM_STEP:
                    started.set()
                    await release.wait()
                if model_id == "model-b":
                    raise ValueError("bad input")
                return await super().execute(model_id, kind, payload)

        server = Engine(FailingExecutor())
        for model_id in ("model-a", "model-b", "model-c"):
            await server.accept_model(model_id, {})
        await server.optim_step({"model_id": "model-c", "seq_id": 1, "adam_params": {}})
        await started.wait()
        await forward(server, 1, model_id="model-a")
        await forward(server, 1, model_id="model-b")

        release.set()
        good = await server.retrieve_future("model-a:1", timeout=1.0)
        bad = await server.retrieve_future("model-b:1", timeout=1.0)
        assert good.status == FutureStatus.COMPLETE
        assert bad.status == FutureStatus.FAILED and "bad input" in bad.error
        await server.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("error", "neighbour_status", "reruns"),
    [
        # Each request reruns alone, before the neighbour's next optim_step.
        (TrainerOutOfMemory, FutureStatus.COMPLETE, [("model-a",), ("model-b",)]),
        # Other failures may have changed state, so nothing reruns.
        (RuntimeError, FutureStatus.FAILED, []),
    ],
)
def test_packed_forward_backward_out_of_memory_fails_only_the_oversized_request(
    error, neighbour_status, reruns
) -> None:
    async def run() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        class Executor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                if kind == OperationKind.OPTIM_STEP:
                    if not started.is_set():
                        started.set()
                        await release.wait()
                    calls.append((model_id, kind.value))
                return await super().execute(model_id, kind, payload)

            async def execute_forward_backward_batch(self, executions):
                models = [item.model_id for item in executions]
                calls.append(tuple(models))
                if "model-a" in models:
                    raise error("out of GPU memory")
                return await super().execute_forward_backward_batch(executions)

        server = Engine(Executor())
        for model_id in ("model-a", "model-b", "model-c"):
            await server.accept_model(model_id, {})
        await server.optim_step({"model_id": "model-c", "seq_id": 1, "adam_params": {}})
        await started.wait()
        await forward_backward(server, 1, model_id="model-a")
        await forward_backward(server, 1, model_id="model-b")
        await server.optim_step({"model_id": "model-b", "seq_id": 2, "adam_params": {}})

        release.set()
        oversized = await server.retrieve_future("model-a:1", timeout=1.0)
        neighbour = await server.retrieve_future("model-b:1", timeout=1.0)
        await server.retrieve_future("model-b:2", timeout=1.0)
        assert oversized.status == FutureStatus.FAILED
        assert "out of GPU memory" in oversized.error
        assert neighbour.status == neighbour_status
        assert calls[1:] == [
            ("model-a", "model-b"),
            *reruns,
            ("model-b", "optim_step"),
        ]
        await server.close()

    asyncio.run(run())


def test_batches_consecutive_forward_backward_for_one_model() -> None:
    async def run() -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        batches = []

        class RecordingExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                batches.append(
                    [
                        (item.model_id, *item.payload.data[0].model_input.to_ints())
                        for item in executions
                    ]
                )
                if len(batches) == 1:
                    first_started.set()
                    await release_first.wait()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(RecordingExecutor())
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})

        await forward_backward(server, 1)
        await first_started.wait()
        await forward_backward(server, 2)
        await forward_backward(server, 3)
        await server.optim_step(
            {"model_id": "model-a", "seq_id": 4, "adam_params": {"learning_rate": 0.1}}
        )
        await forward_backward(server, 5)
        await forward_backward(server, 1, model_id="model-b")
        await forward_backward(server, 2, model_id="model-b")

        release_first.set()
        for request_id in ("model-a:5", "model-b:2"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        assert batches == [
            [("model-a", 1)],
            [("model-b", 1), ("model-a", 2), ("model-b", 2), ("model-a", 3)],
            [("model-a", 5)],
        ]
        await server.close()

    asyncio.run(run())


def test_forward_backward_batch_limit_splits_coalesced_work() -> None:
    async def run() -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        batches = []

        class RecordingExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                batches.append(
                    [
                        (item.model_id, *item.payload.data[0].model_input.to_ints())
                        for item in executions
                    ]
                )
                if len(batches) == 1:
                    first_started.set()
                    await release_first.wait()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(RecordingExecutor(), max_forward_backward_batch=2)
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})

        await forward_backward(server, 1)
        await first_started.wait()
        await forward_backward(server, 2)
        await forward_backward(server, 3)
        await forward_backward(server, 1, model_id="model-b")

        release_first.set()
        for request_id in ("model-a:3", "model-b:1"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        assert [len(batch) for batch in batches] == [1, 2, 1]
        assert batches[1] == [("model-b", 1), ("model-a", 2)]
        await server.close()

    asyncio.run(run())


def test_forward_backward_models_limit_keeps_clients_in_separate_batches() -> None:
    async def run() -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        batches: list[list[tuple[str, int]]] = []

        class RecordingExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                batches.append(
                    [
                        (item.model_id, *item.payload.data[0].model_input.to_ints())
                        for item in executions
                    ]
                )
                if len(batches) == 1:
                    first_started.set()
                    await release_first.wait()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(RecordingExecutor(), max_forward_backward_models=1)
        await server.accept_model("model-a", {})
        await server.accept_model("model-b", {})

        await forward_backward(server, 1)
        await first_started.wait()
        await forward_backward(server, 2)
        await forward_backward(server, 3)
        await forward_backward(server, 1, model_id="model-b")

        release_first.set()
        for request_id in ("model-a:3", "model-b:1"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        # model-a just ran, so fair sharing gives model-b the next turn before
        # model-a coalesces its remaining queued requests.
        assert batches == [
            [("model-a", 1)],
            [("model-b", 1)],
            [("model-a", 2), ("model-a", 3)],
        ]
        await server.close()

    asyncio.run(run())


def test_short_operations_run_first_then_forward_backward_oldest_first() -> None:
    async def run() -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        order: list[tuple[str, str]] = []

        class RecordingExecutor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                if kind != OperationKind.FORWARD_BACKWARD:
                    order.append((model_id, kind.value))
                return await super().execute(model_id, kind, payload)

            async def execute_forward_backward_batch(self, executions):
                order.extend((item.model_id, "forward_backward") for item in executions)
                if len(order) == 1:
                    first_started.set()
                    await release_first.wait()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(RecordingExecutor(), max_forward_backward_models=1)
        for model_id in ("model-a", "model-b", "model-c"):
            await server.accept_model(model_id, {})

        await forward_backward(server, 1)
        await first_started.wait()
        await forward_backward(server, 1, model_id="model-c")
        await forward_backward(server, 1, model_id="model-b")
        await server.optim_step({"model_id": "model-a", "seq_id": 2, "adam_params": {}})

        release_first.set()
        for request_id in ("model-a:2", "model-b:1", "model-c:1"):
            state = await server.retrieve_future(request_id, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
        assert order == [
            ("model-a", "forward_backward"),
            ("model-a", "optim_step"),
            ("model-c", "forward_backward"),
            ("model-b", "forward_backward"),
        ]
        await server.close()

    asyncio.run(run())


def test_forward_and_load_wait_their_turn_behind_older_forward_backward() -> None:
    async def run() -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        order: list[tuple[str, str]] = []

        class RecordingExecutor(EchoExecutor):
            async def execute(self, model_id, kind, payload):
                if kind == OperationKind.LOAD_WEIGHTS:
                    order.append((model_id, kind.value))
                return await super().execute(model_id, kind, payload)

            async def execute_forward_backward_batch(self, executions):
                order.extend((item.model_id, item.kind.value) for item in executions)
                if len(order) == 1:
                    first_started.set()
                    await release_first.wait()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(RecordingExecutor(), max_forward_backward_models=1)
        for model_id in ("model-a", "model-b", "model-c", "model-d"):
            await server.accept_model(model_id, {})

        await forward_backward(server, 1)
        await first_started.wait()
        await forward_backward(server, 1, model_id="model-b")
        await server.forward(
            {
                "model_id": "model-c",
                "seq_id": 1,
                "forward_input": {
                    "data": [
                        {
                            "model_input": {"chunks": [{"tokens": [1]}]},
                            "loss_fn_inputs": {},
                        }
                    ],
                    "loss_fn": "cross_entropy",
                },
            }
        )
        await server.load_weights(
            {"model_id": "model-d", "seq_id": 1, "path": "weights/0001"}
        )

        release_first.set()
        for request_id in ("model-b:1", "model-c:1", "model-d:1"):
            await server.retrieve_future(request_id, timeout=1.0)
        assert order == [
            ("model-a", "forward_backward"),
            ("model-b", "forward_backward"),
            ("model-c", "forward"),
            ("model-d", "load_weights"),
        ]
        await server.close()

    asyncio.run(run())


def test_forward_backward_models_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_forward_backward_models"):
        Engine(EchoExecutor(), max_forward_backward_models=0)


def test_forward_backward_batch_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_forward_backward_batch"):
        Engine(EchoExecutor(), max_forward_backward_batch=0)


def test_batches_forward_backward_buffered_during_previous_batch() -> None:
    async def run() -> None:
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        second_started = asyncio.Event()
        batches = []

        class RecordingExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                batches.append([item.model_id for item in executions])
                if len(batches) == 1:
                    first_started.set()
                    await release_first.wait()
                else:
                    second_started.set()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(RecordingExecutor())
        for model_id in ("model-a", "model-b", "model-c"):
            await server.accept_model(model_id, {})

        await forward_backward(server, 1, model_id="model-a")
        await first_started.wait()
        await asyncio.gather(
            forward_backward(server, 1, model_id="model-b"),
            forward_backward(server, 1, model_id="model-c"),
        )

        release_first.set()
        await asyncio.wait_for(second_started.wait(), timeout=1.0)
        assert batches == [["model-a"], ["model-b", "model-c"]]
        await server.close()

    asyncio.run(run())


def test_close_waits_for_active_capture_and_persistence() -> None:
    async def run() -> None:
        capture_started = asyncio.Event()
        release_capture = asyncio.Event()
        calls = []

        class CheckpointExecutor(EchoExecutor):
            async def capture_checkpoint(self, model_id, payload):
                calls.append("capture")
                capture_started.set()
                await release_capture.wait()
                return {"snapshot_id": "snapshot-1"}

            async def persist_checkpoint(self, model_id, payload, snapshot):
                calls.append("persist")
                return {"path": "/checkpoint", "type": "save_weights"}

        server = Engine(CheckpointExecutor())
        await server.accept_model("model-a", {})
        await server.save_weights(
            {"model_id": "model-a", "seq_id": 1, "name": "snapshot-1"}
        )
        await capture_started.wait()

        closing = asyncio.create_task(server.close())
        await asyncio.sleep(0)
        assert not closing.done()
        release_capture.set()
        await closing

        assert calls == ["capture", "persist"]

    asyncio.run(run())


def test_checkpoint_persistence_overlaps_later_gpu_operations() -> None:
    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        executed = []

        class CheckpointExecutor(EchoExecutor):
            async def capture_checkpoint(self, model_id, payload):
                executed.append(("capture", model_id))
                return {"snapshot_id": "snapshot-1"}

            async def persist_checkpoint(self, model_id, payload, snapshot):
                executed.append(("persist", model_id))
                persist_started.set()
                await release_persist.wait()
                return {"path": "/checkpoints/snapshot-1", "type": "save_weights"}

            async def execute(self, model_id, kind, payload):
                executed.append((kind.value, model_id))
                return await super().execute(model_id, kind, payload)

        server = Engine(CheckpointExecutor())
        await server.accept_model("model-a", {})
        save_id = await server.save_weights(
            {"model_id": "model-a", "seq_id": 1, "name": "snapshot-1"}
        )
        forward_id = await forward_backward(server, 2)

        await asyncio.wait_for(persist_started.wait(), 1.0)
        forward = await server.retrieve_future(forward_id, timeout=1.0)
        assert forward.status == FutureStatus.COMPLETE
        assert (await server.retrieve_future(save_id)).status == FutureStatus.PENDING
        assert executed[0] == ("capture", "model-a")
        assert set(executed[1:3]) == {
            ("persist", "model-a"),
            ("forward_backward", "model-a"),
        }

        release_persist.set()
        saved = await server.retrieve_future(save_id, timeout=1.0)
        assert saved.status == FutureStatus.COMPLETE
        assert saved.result == {
            "path": "/checkpoints/snapshot-1",
            "type": "save_weights",
        }
        await server.close()

    asyncio.run(run())


def test_checkpoint_persistence_does_not_block_sampler_publication() -> None:
    async def run() -> None:
        checkpoint_started = asyncio.Event()
        release_checkpoint = asyncio.Event()
        sampler_completed = asyncio.Event()

        class SplitPersistenceExecutor(EchoExecutor):
            async def persist_snapshot(
                self,
                model_id,
                kind,
                payload,
                capture,
            ):
                if kind == OperationKind.SAVE_WEIGHTS:
                    checkpoint_started.set()
                    await release_checkpoint.wait()
                    return {
                        "path": "/checkpoints/snapshot-1",
                        "type": "save_weights",
                    }
                sampler_completed.set()
                return capture["publication"]

        server = Engine(SplitPersistenceExecutor())
        await server.accept_model("model-a", {})
        checkpoint_id = await server.save_weights(
            {"model_id": "model-a", "seq_id": 1, "name": "snapshot-1"}
        )
        sampler_id = await server.save_weights_for_sampler(
            {
                "model_id": "model-a",
                "seq_id": 2,
                "publish_version": 1,
            }
        )

        await asyncio.wait_for(checkpoint_started.wait(), timeout=1.0)
        await asyncio.wait_for(sampler_completed.wait(), timeout=1.0)
        assert (await server.retrieve_future(checkpoint_id)).status == (
            FutureStatus.PENDING
        )
        assert (await server.retrieve_future(sampler_id)).status == (
            FutureStatus.COMPLETE
        )

        release_checkpoint.set()
        await server.close()

    asyncio.run(run())


def test_next_capture_waits_for_previous_persistence() -> None:
    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        captures = []

        class CheckpointExecutor(EchoExecutor):
            async def capture_checkpoint(self, model_id, payload):
                captures.append(payload.destination)
                return {"snapshot_id": payload.destination}

            async def persist_checkpoint(self, model_id, payload, snapshot):
                if payload.destination == "first":
                    persist_started.set()
                    await release_persist.wait()
                return {"path": payload.destination, "type": "save_weights"}

        server = Engine(CheckpointExecutor())
        await server.accept_model("model-a", {})
        first = await server.save_weights(
            {"model_id": "model-a", "seq_id": 1, "name": "first"}
        )
        second = await server.save_weights(
            {"model_id": "model-a", "seq_id": 2, "name": "second"}
        )
        await persist_started.wait()
        await asyncio.sleep(0.01)
        assert captures == ["first"]

        release_persist.set()
        assert (await server.retrieve_future(first, timeout=1)).status == (
            FutureStatus.COMPLETE
        )
        assert (await server.retrieve_future(second, timeout=1)).status == (
            FutureStatus.COMPLETE
        )
        assert captures == ["first", "second"]
        await server.close()

    asyncio.run(run())


def test_load_waits_for_pending_persistence() -> None:
    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        executed = []

        class CheckpointExecutor(EchoExecutor):
            async def capture_checkpoint(self, model_id, payload):
                executed.append(("capture", model_id))
                return {"snapshot_id": "snapshot-1"}

            async def persist_checkpoint(self, model_id, payload, snapshot):
                executed.append(("persist", model_id))
                persist_started.set()
                await release_persist.wait()
                return {"path": "/checkpoints/snapshot-1", "type": "save_weights"}

            async def execute(self, model_id, kind, payload):
                executed.append((kind.value, model_id))
                return await super().execute(model_id, kind, payload)

        server = Engine(CheckpointExecutor())
        await server.accept_model("model-a", {})
        await server.save_weights(
            {"model_id": "model-a", "seq_id": 1, "name": "snapshot-1"}
        )
        load_id = await server.load_weights(
            {
                "model_id": "model-a",
                "seq_id": 2,
                "path": "/checkpoints/previous",
            }
        )

        await asyncio.wait_for(persist_started.wait(), 1.0)
        assert (await server.retrieve_future(load_id)).status == FutureStatus.PENDING
        assert executed == [("capture", "model-a"), ("persist", "model-a")]

        release_persist.set()
        loaded = await server.retrieve_future(load_id, timeout=1.0)
        assert loaded.status == FutureStatus.COMPLETE
        assert executed[-1] == ("load_weights", "model-a")
        await server.close()

    asyncio.run(run())


def test_unload_waits_for_pending_persistence() -> None:
    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        executed = []

        class CheckpointExecutor(EchoExecutor):
            async def capture_checkpoint(self, model_id, payload):
                executed.append(("capture", model_id))
                return {"snapshot_id": "snapshot-1"}

            async def persist_checkpoint(self, model_id, payload, snapshot):
                executed.append(("persist", model_id))
                persist_started.set()
                await release_persist.wait()
                executed.append(("persist_done", model_id))
                return {"path": "/checkpoints/snapshot-1", "type": "save_weights"}

            async def unload_model(self, model_id):
                executed.append(("unload", model_id))

        server = Engine(CheckpointExecutor())
        await server.accept_model("model-a", {})
        await server.save_weights(
            {"model_id": "model-a", "seq_id": 1, "name": "snapshot-1"}
        )
        await asyncio.wait_for(persist_started.wait(), 1.0)

        unloading = asyncio.create_task(server.unload_model("model-a"))
        await asyncio.sleep(0.05)
        assert not unloading.done()
        assert executed == [("capture", "model-a"), ("persist", "model-a")]

        release_persist.set()
        await unloading
        assert executed == [
            ("capture", "model-a"),
            ("persist", "model-a"),
            ("persist_done", "model-a"),
            ("unload", "model-a"),
        ]
        await server.close()

    asyncio.run(run())


def test_sampler_persistence_overlaps_later_gpu_operations() -> None:
    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        executed = []

        class SamplerExecutor(EchoExecutor):
            async def capture_snapshot(self, model_id, kind, payload):
                assert kind.value == "save_weights_for_sampler"
                executed.append(("capture_sampler", model_id))
                return {"capture_id": "sampler-1", "publish_version": 1}

            async def persist_snapshot(
                self,
                model_id,
                kind,
                payload,
                capture,
            ):
                assert kind.value == "save_weights_for_sampler"
                executed.append(("persist_sampler", model_id))
                persist_started.set()
                await release_persist.wait()
                return {"publish_version": capture["publish_version"]}

            async def execute(self, model_id, kind, payload):
                executed.append((kind.value, model_id))
                return await super().execute(model_id, kind, payload)

        server = Engine(SamplerExecutor())
        await server.accept_model("model-a", {})
        save_id = await server.save_weights_for_sampler(
            {
                "model_id": "model-a",
                "seq_id": 1,
                "publish_version": 1,
            }
        )
        forward_id = await forward_backward(server, 2)

        await asyncio.wait_for(persist_started.wait(), 1.0)
        forward = await server.retrieve_future(forward_id, timeout=1.0)
        assert forward.status == FutureStatus.COMPLETE
        assert (await server.retrieve_future(save_id)).status == FutureStatus.PENDING
        assert executed[0] == ("capture_sampler", "model-a")

        release_persist.set()
        saved = await server.retrieve_future(save_id, timeout=1.0)
        assert saved.status == FutureStatus.COMPLETE
        assert saved.result == {"publish_version": 1}
        await server.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["checkpoint", "sampler"])
def test_busy_persistence_lane_does_not_block_other_clients_training(kind):
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()
        captures = []

        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, operation_kind, payload):
                captures.append(model_id)
                return {}

            async def persist_snapshot(
                self, model_id, operation_kind, payload, capture
            ):
                if model_id == "a":
                    started.set()
                    await release.wait()
                return {"publish_version": 1}

        server = Engine(Executor(), sampler_persistence_concurrency=1)
        for model in ("a", "b", "c"):
            await server.accept_model(model, {})

        async def save(model):
            request = {"model_id": model, "seq_id": 1}
            if kind == "checkpoint":
                return await server.save_weights({**request, "name": model})
            return await server.save_weights_for_sampler(
                {**request, "publish_version": 1}
            )

        try:
            first = await save("a")
            await asyncio.wait_for(started.wait(), 1)
            second = await save("b")
            train = await forward_backward(server, 1, model_id="c")
            assert (
                await server.retrieve_future(train, timeout=0.1)
            ).status == FutureStatus.COMPLETE
            assert captures == ["a"]
            assert (await server.retrieve_future(second)).status == FutureStatus.PENDING
            release.set()
            assert (
                await server.retrieve_future(first, timeout=1)
            ).status == FutureStatus.COMPLETE
            assert (
                await server.retrieve_future(second, timeout=1)
            ).status == FutureStatus.COMPLETE
            assert captures == ["a", "b"]
        finally:
            release.set()
            await server.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["checkpoint", "sampler"])
@pytest.mark.parametrize("failure_phase", ["capture", "persist"])
def test_serial_persistence_failure_releases_reservation(kind, failure_phase):
    async def run():
        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, operation_kind, payload):
                if model_id == "a" and failure_phase == "capture":
                    raise RuntimeError("capture failed")
                return {}

            async def persist_snapshot(
                self, model_id, operation_kind, payload, capture
            ):
                if model_id == "a" and failure_phase == "persist":
                    raise RuntimeError("persist failed")
                return {"publish_version": 1}

        server = Engine(Executor())
        await server.accept_model("a", {})
        await server.accept_model("b", {})
        try:

            async def save(model):
                if kind == "checkpoint":
                    return await server.save_weights(
                        {"model_id": model, "seq_id": 1, "name": model}
                    )
                return await server.save_weights_for_sampler(
                    {"model_id": model, "seq_id": 1, "publish_version": 1}
                )

            first = await save("a")
            second = await save("b")
            assert (
                await server.retrieve_future(first, timeout=1)
            ).status == FutureStatus.FAILED
            assert (
                await server.retrieve_future(second, timeout=1)
            ).status == FutureStatus.COMPLETE
            assert not server._checkpoint_inflight
            assert not server._sampler_inflight
        finally:
            await server.close()

    asyncio.run(run())


def test_checkpoint_persist_isolates_other_tenants_and_unloads() -> None:
    """Tenant B keeps training, stepping, publishing, and unloading while Tenant A persists."""

    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        executed: list[tuple[str, str]] = []

        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, kind, payload):
                executed.append((f"capture:{kind.value}", model_id))
                return {"snapshot_id": f"{model_id}:{kind.value}"}

            async def persist_snapshot(self, model_id, kind, payload, capture):
                executed.append((f"persist:{kind.value}", model_id))
                if kind == OperationKind.SAVE_WEIGHTS and model_id == "tenant-a":
                    persist_started.set()
                    await release_persist.wait()
                    executed.append(("persist_done:save_weights", model_id))
                return {"path": f"/checkpoints/{model_id}", "type": kind.value}

            async def unload_model(self, model_id):
                executed.append(("unload", model_id))

        server = Engine(Executor(), max_models=4, sampler_persistence_concurrency=2)
        await server.accept_model("tenant-a", {})
        await server.accept_model("tenant-b", {})
        try:
            await server.save_weights(
                {"model_id": "tenant-a", "seq_id": 1, "name": "ckpt-a"}
            )
            await asyncio.wait_for(persist_started.wait(), 1.0)

            # Tenant B runs forward_backward, optim_step, sampler export, and fresh accept_model concurrently.
            fb_b = await forward_backward(server, 1, model_id="tenant-b")
            opt_b = await server.optim_step(
                {
                    "model_id": "tenant-b",
                    "seq_id": 2,
                    "adam_params": {"learning_rate": 1e-4},
                }
            )
            samp_b = await server.save_weights_for_sampler(
                {"model_id": "tenant-b", "seq_id": 3, "publish_version": 1}
            )
            assert (
                await server.retrieve_future(fb_b, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (
                await server.retrieve_future(opt_b, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (
                await server.retrieve_future(samp_b, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert await asyncio.wait_for(server.accept_model("tenant-c", {}), 1.0)

            # Unloading tenant-b runs immediately; unloading tenant-a waits for its persist.
            unload_a = asyncio.create_task(server.unload_model("tenant-a"))
            await asyncio.wait_for(server.unload_model("tenant-b"), 1.0)
            assert not unload_a.done()
            assert ("unload", "tenant-b") in executed
            assert ("unload", "tenant-a") not in executed

            release_persist.set()
            await asyncio.wait_for(unload_a, 1.0)
            assert executed.index(("persist_done:save_weights", "tenant-a")) < (
                executed.index(("unload", "tenant-a"))
            )
        finally:
            await server.close()

    asyncio.run(run())


def test_load_and_checkpoint_accept_defer_without_blocking_other_tenants() -> None:
    """LOAD_WEIGHTS and accept_model(checkpoint=...) defer while a checkpoint persists without stalling Tenant C."""

    async def run() -> None:
        persist_started = asyncio.Event()
        release_persist = asyncio.Event()
        events: list[tuple[str, str]] = []

        class Executor(EchoExecutor):
            async def accept_model(self, model_id, spec):
                events.append(("accept", model_id))

            async def capture_snapshot(self, model_id, kind, payload):
                events.append(("capture", model_id))
                return {"snapshot_id": "snap-a"}

            async def persist_snapshot(self, model_id, kind, payload, capture):
                events.append(("persist", model_id))
                persist_started.set()
                await release_persist.wait()
                events.append(("persist_done", model_id))
                return {"path": "/checkpoints/ckpt-a/tenant-a", "type": "save_weights"}

            async def execute(self, model_id, kind, payload):
                events.append((kind.value, model_id))
                return await super().execute(model_id, kind, payload)

        server = Engine(Executor(), max_models=4)
        for model_id in ("tenant-a", "tenant-b", "tenant-c"):
            await server.accept_model(model_id, {})
        try:
            save_a = await server.save_weights(
                {"model_id": "tenant-a", "seq_id": 1, "name": "ckpt-a"}
            )
            await asyncio.wait_for(persist_started.wait(), 1.0)

            load_b = await server.load_weights(
                {
                    "model_id": "tenant-b",
                    "seq_id": 1,
                    "path": "/checkpoints/ckpt-a/tenant-a/",
                }
            )
            accept_d = asyncio.create_task(
                server.accept_model(
                    "tenant-d",
                    {"checkpoint": {"uri": "/checkpoints/ckpt-a/tenant-a/"}},
                )
            )
            # Tenant C still executes forward_backward while Tenant B and D wait.
            fb_c = await forward_backward(server, 1, model_id="tenant-c")
            assert (
                await server.retrieve_future(fb_c, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (await server.retrieve_future(load_b)).status == FutureStatus.PENDING
            assert not accept_d.done()

            release_persist.set()
            assert (
                await server.retrieve_future(save_a, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (
                await server.retrieve_future(load_b, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert await asyncio.wait_for(accept_d, 1.0)
            done_idx = events.index(("persist_done", "tenant-a"))
            assert events.index(("load_weights", "tenant-b")) > done_idx
            assert events.index(("accept", "tenant-d")) > done_idx
        finally:
            await server.close()

    asyncio.run(run())


def test_load_waits_for_own_sampler_publish_and_does_not_starve_behind_saves() -> None:
    """LOAD_WEIGHTS waits for its own sampler publish, never blocks on another's, and runs ahead of queued saves."""

    async def run() -> None:
        sampler_started = asyncio.Event()
        release_sampler = asyncio.Event()
        ckpt_started = asyncio.Event()
        release_ckpt = asyncio.Event()
        events: list[tuple[str, str]] = []

        class Executor(EchoExecutor):
            async def capture_snapshot(self, model_id, kind, payload):
                events.append((f"capture:{kind.value}", model_id))
                return {"id": f"{model_id}:{kind.value}"}

            async def persist_snapshot(self, model_id, kind, payload, capture):
                events.append((f"persist:{kind.value}", model_id))
                if kind == OperationKind.SAVE_WEIGHTS_FOR_SAMPLER:
                    sampler_started.set()
                    await release_sampler.wait()
                    events.append(("sampler_done", model_id))
                    return {"path": f"/bulletin/{model_id}", "type": kind.value}
                if model_id == "tenant-c":
                    ckpt_started.set()
                    await release_ckpt.wait()
                events.append(("ckpt_done", model_id))
                return {"path": f"/checkpoints/{model_id}", "type": kind.value}

            async def execute(self, model_id, kind, payload):
                events.append((kind.value, model_id))
                return await super().execute(model_id, kind, payload)

        server = Engine(Executor(), max_models=4)
        for model_id in ("tenant-a", "tenant-b", "tenant-c", "tenant-d"):
            await server.accept_model(model_id, {})
        try:
            # 1) Same-model LOAD_WEIGHTS waits for its own sampler publish, while another model's load proceeds.
            samp_a = await server.save_weights_for_sampler(
                {"model_id": "tenant-a", "seq_id": 1, "publish_version": 1}
            )
            await asyncio.wait_for(sampler_started.wait(), 1.0)
            load_a = await server.load_weights(
                {"model_id": "tenant-a", "seq_id": 2, "path": "/checkpoints/ckpt/a"}
            )
            load_b = await server.load_weights(
                {"model_id": "tenant-b", "seq_id": 1, "path": "/checkpoints/ckpt/b"}
            )
            assert (
                await server.retrieve_future(load_b, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (await server.retrieve_future(load_a)).status == FutureStatus.PENDING
            release_sampler.set()
            assert (
                await server.retrieve_future(samp_a, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (
                await server.retrieve_future(load_a, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert events.index(("sampler_done", "tenant-a")) < events.index(
                ("load_weights", "tenant-a")
            )

            # 2) Queued LOAD_WEIGHTS runs ahead of another tenant's queued SAVE_WEIGHTS once persist finishes.
            save_c = await server.save_weights(
                {"model_id": "tenant-c", "seq_id": 1, "name": "c1"}
            )
            await asyncio.wait_for(ckpt_started.wait(), 1.0)
            save_d = await server.save_weights(
                {"model_id": "tenant-d", "seq_id": 1, "name": "d1"}
            )
            load_b2 = await server.load_weights(
                {"model_id": "tenant-b", "seq_id": 2, "path": "/checkpoints/ckpt/b"}
            )
            release_ckpt.set()
            for req in (save_c, load_b2, save_d):
                assert (
                    await server.retrieve_future(req, timeout=1.0)
                ).status == FutureStatus.COMPLETE
            assert events.index(
                ("load_weights", "tenant-b"), events.index(("ckpt_done", "tenant-c"))
            ) < events.index(("capture:save_weights", "tenant-d"))
        finally:
            await server.close()

    asyncio.run(run())


async def _multi_datum_forward_backward(
    server: Engine,
    seq_id: int,
    *,
    model_id: str = "model-a",
    datum_lengths: list[int],
    loss_fn: str = "cross_entropy",
) -> str:
    body = json.dumps(
        {
            "model_id": model_id,
            "seq_id": seq_id,
            "forward_backward_input": {
                "loss_fn": loss_fn,
                "data": [
                    {
                        "model_input": {
                            "chunks": [
                                {"tokens": list(range(i * 10 + 1, i * 10 + 1 + length))}
                            ]
                        },
                        "loss_fn_inputs": {
                            "target_tokens": {
                                "data": list(range(1, length + 1)),
                                "dtype": "int64",
                                "shape": [length],
                            }
                        },
                    }
                    for i, length in enumerate(datum_lengths)
                ],
            },
        }
    ).encode()
    return await server.forward_backward(body, "application/json")


def test_fair_sharing_gives_equal_gpu_time_and_clamps_idle_wakeup() -> None:
    async def run() -> None:
        clock = [100.0]
        order: list[tuple[str, int]] = []
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        woken = False

        class TimedExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                nonlocal woken
                assert len(executions) == 1
                item = executions[0]
                order.append(
                    (item.model_id, item.payload.data[0].model_input.to_ints()[0])
                )
                if len(order) == 1:
                    first_started.set()
                    await release_first.wait()
                # model-a costs 10s per op, model-b costs 2s per op, model-c costs 2s.
                clock[0] += 10.0 if item.model_id == "model-a" else 2.0
                if not woken and len(order) == 4:
                    woken = True
                    await forward_backward(server, 1, model_id="model-c")
                    await forward_backward(server, 2, model_id="model-c")
                return await super().execute_forward_backward_batch(executions)

        server = Engine(
            TimedExecutor(),
            max_forward_backward_batch=1,
            max_forward_backward_models=1,
            monotonic=lambda: clock[0],
        )
        for model_id in ("model-a", "model-b", "model-c"):
            await server.accept_model(model_id, {})
        try:
            await forward_backward(server, 1, model_id="model-a")
            await first_started.wait()
            for seq_id in (2, 3):
                await forward_backward(server, seq_id, model_id="model-a")
            for seq_id in range(1, 6):
                await forward_backward(server, seq_id, model_id="model-b")
            release_first.set()
            for req in ("model-a:3", "model-b:5", "model-c:2"):
                state = await server.retrieve_future(req, timeout=1.0)
                assert state.status == FutureStatus.COMPLETE

            # model-a burned 10s on op 1, so model-b runs multiple 2s ops to catch up
            # before model-a runs again. When model-c wakes up mid-run, its virtual
            # clock clamps to the active clock rather than 0, so it interleaves fairly
            # instead of starving model-b behind a backlog of hoarded credits.
            a2_idx = order.index(("model-a", 2))
            b_before_a2 = sum(1 for mid, _ in order[:a2_idx] if mid == "model-b")
            assert b_before_a2 >= 4
            assert order.index(("model-b", 4)) < order.index(("model-c", 2))
            assert order.index(("model-b", 5)) < order.index(("model-a", 2))
            assert order.index(("model-c", 1)) < order.index(("model-a", 2))
        finally:
            await server.close()

    asyncio.run(run())


def test_token_quantum_slices_large_forward_backward_and_interleaves_clients() -> None:
    async def run() -> None:
        clock = [1.0]
        first_chunk_started = asyncio.Event()
        release_first_chunk = asyncio.Event()
        events: list[tuple[str, str, int]] = []

        class SlicingExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                for item in executions:
                    events.append((item.model_id, "fb", len(item.payload.data)))
                if len(events) == 1:
                    first_chunk_started.set()
                    await release_first_chunk.wait()
                clock[0] += sum(
                    sum(d.model_input.length for d in item.payload.data)
                    for item in executions
                )
                return await super().execute_forward_backward_batch(executions)

            async def execute(self, model_id, kind, payload):
                if kind != OperationKind.FORWARD_BACKWARD:
                    events.append((model_id, kind.value, 0))
                    clock[0] += 1.0
                return await super().execute(model_id, kind, payload)

        server = Engine(
            SlicingExecutor(),
            max_forward_backward_tokens=8,
            monotonic=lambda: clock[0],
        )
        await server.accept_model("heavy", {"rank": 8})
        await server.accept_model("light", {"rank": 8})
        try:
            # 6 datums * 4 tokens = 24 tokens -> 3 slices of 2 datums (8 tokens each).
            heavy_fb = await _multi_datum_forward_backward(
                server, 1, model_id="heavy", datum_lengths=[4, 4, 4, 4, 4, 4]
            )
            heavy_opt = await server.optim_step(
                {"model_id": "heavy", "seq_id": 2, "adam_params": {}}
            )
            await first_chunk_started.wait()

            # Light client submits an incompatible loss_fn op + optim_step while heavy
            # is on slice 0; both must interleave before heavy finishes slice 2.
            light_fb = await _multi_datum_forward_backward(
                server, 1, model_id="light", datum_lengths=[4], loss_fn="ppo"
            )
            light_opt = await server.optim_step(
                {"model_id": "light", "seq_id": 2, "adam_params": {}}
            )
            release_first_chunk.set()

            for req in (light_fb, light_opt, heavy_fb, heavy_opt):
                state = await server.retrieve_future(req, timeout=1.0)
                assert state.status == FutureStatus.COMPLETE

            heavy_fb_indices = [
                i
                for i, (mid, kind, _) in enumerate(events)
                if mid == "heavy" and kind == "fb"
            ]
            assert [events[i][2] for i in heavy_fb_indices] == [2, 2, 2]
            light_fb_idx = events.index(("light", "fb", 1))
            light_opt_idx = events.index(("light", "optim_step", 0))
            heavy_opt_idx = events.index(("heavy", "optim_step", 0))
            assert (
                heavy_fb_indices[0] < light_fb_idx < light_opt_idx < heavy_fb_indices[1]
            )
            assert heavy_fb_indices[-1] < heavy_opt_idx

            # Solo client skips token-quantum slicing once light unloads.
            await server.unload_model("light")
            events.clear()
            solo_fb = await _multi_datum_forward_backward(
                server, 3, model_id="heavy", datum_lengths=[4, 4, 4, 4, 4, 4]
            )
            assert (
                await server.retrieve_future(solo_fb, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert events == [("heavy", "fb", 6)]
        finally:
            await server.close()

    asyncio.run(run())


@pytest.mark.parametrize("encoded", [False, True])
def test_chunked_forward_backward_merges_outputs_and_metrics(encoded: bool) -> None:
    async def run() -> None:
        class MetricExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                results = []
                for item in executions:
                    data = item.payload.data
                    losses = [float(d.model_input.to_ints()[0]) for d in data]
                    lengths = [d.model_input.length for d in data]
                    trained = sum(length - 1 for length in lengths)
                    total_loss = sum(losses)
                    total_resp = sum(lengths)
                    kl_sum = sum(loss * 0.5 for loss in losses)
                    result: object = {
                        "loss_fn_output_type": "ArrayRecord",
                        "loss_fn_outputs": [
                            {
                                "loss:sum": {
                                    "data": [loss],
                                    "dtype": "float32",
                                    "shape": [1],
                                },
                                "logprobs": {
                                    "data": [-loss] * length,
                                    "dtype": "float32",
                                    "shape": [length],
                                },
                            }
                            for loss, length in zip(losses, lengths, strict=True)
                        ],
                        "metrics": {
                            "loss:sum": total_loss,
                            "loss:mean": total_loss / max(total_resp, 1),
                            "tokens:sum": float(trained),
                            "n_sequences:sum": float(len(data)),
                            "response_length:mean": total_resp / max(len(data), 1),
                            "kl:sum": kl_sum,
                            "kl:mean": kl_sum / max(trained, 1),
                        },
                    }
                    if encoded:
                        result = encode_forward_backward_exact(result)
                        assert isinstance(result, EncodedResult)
                    results.append(result)
                return results

        server = Engine(MetricExecutor(), max_forward_backward_tokens=9)
        await server.accept_model("a", {})
        await server.accept_model("b", {})
        try:
            # 5 datums with lengths [4, 5, 3, 6, 4] -> chunks [4, 5], [3, 6], [4].
            req = await _multi_datum_forward_backward(
                server, 1, model_id="a", datum_lengths=[4, 5, 3, 6, 4]
            )
            state = await server.retrieve_future(req, timeout=1.0)
            assert state.status == FutureStatus.COMPLETE
            out = (
                state.result.to_json()
                if isinstance(state.result, EncodedResult)
                else state.result
            )
            assert isinstance(out, dict)
            assert len(out["loss_fn_outputs"]) == 5
            assert [item["loss:sum"]["data"][0] for item in out["loss_fn_outputs"]] == [
                1.0,
                11.0,
                21.0,
                31.0,
                41.0,
            ]
            metrics = out["metrics"]
            expected_loss = 1.0 + 11.0 + 21.0 + 31.0 + 41.0
            expected_resp = 4 + 5 + 3 + 6 + 4
            expected_trained = 3 + 4 + 2 + 5 + 3
            assert metrics["loss:sum"] == pytest.approx(expected_loss)
            assert metrics["loss:mean"] == pytest.approx(expected_loss / expected_resp)
            assert metrics["tokens:sum"] == pytest.approx(expected_trained)
            assert metrics["n_sequences:sum"] == pytest.approx(5.0)
            assert metrics["response_length:mean"] == pytest.approx(expected_resp / 5.0)
            assert metrics["kl:sum"] == pytest.approx(expected_loss * 0.5)
            assert metrics["kl:mean"] == pytest.approx(
                (expected_loss * 0.5) / expected_trained
            )
        finally:
            await server.close()

    asyncio.run(run())


def test_chunked_forward_backward_handles_mid_chunk_failure_and_unload() -> None:
    async def run() -> None:
        slice_started = asyncio.Event()
        release_slice = asyncio.Event()
        dispatched: list[tuple[str, int]] = []
        finished_in_observer: list[tuple[str, FutureStatus]] = []
        fail_on_second = True

        class Observer:
            def register_model(self, model_id: str, spec: object) -> None:
                pass

            def forget_model(self, model_id: str) -> None:
                pass

            def begin(self, operation: Operation) -> None:
                pass

            def reuse(self, request_id: str) -> None:
                pass

            def finish(self, operation: Operation, state: FutureState) -> None:
                finished_in_observer.append((operation.request_id, state.status))

            def set_activity(self, lane: str, activity: str) -> None:
                pass

            def state(
                self, models: tuple[str, ...], state: str, **detail: object
            ) -> None:
                pass

            def span(
                self,
                models: tuple[str, ...],
                operation: str,
                lane: str,
                started: float,
                ended: float,
                **detail: object,
            ) -> None:
                pass

        class FlakyExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                nonlocal fail_on_second
                item = executions[0]
                dispatched.append((item.model_id, len(item.payload.data)))
                if item.model_id == "a" and fail_on_second and len(dispatched) == 2:
                    fail_on_second = False
                    raise TrainerOutOfMemory("oom on chunk 1")
                if item.model_id == "b" and len(dispatched) == 4:
                    slice_started.set()
                    await release_slice.wait()
                return await super().execute_forward_backward_batch(executions)

        server = Engine(
            FlakyExecutor(),
            max_forward_backward_tokens=4,
            observer=Observer(),
        )
        await server.accept_model("a", {"lora_config": {"rank": 8}})
        await server.accept_model("b", {"lora_config": {"rank": 8}})
        try:
            # 1) Mid-chunk forward_backward failure fences dirty gradients until load_weights.
            failed_req = await _multi_datum_forward_backward(
                server, 1, model_id="a", datum_lengths=[4, 4, 4]
            )
            fenced_opt = await server.optim_step(
                {"model_id": "a", "seq_id": 2, "adam_params": {}}
            )
            reload_req = await server.load_weights(
                {"model_id": "a", "seq_id": 3, "path": "tinker://a/weights/ckpt"}
            )
            recovered_req = await _multi_datum_forward_backward(
                server, 4, model_id="a", datum_lengths=[4]
            )
            assert (
                await server.retrieve_future(failed_req, timeout=1.0)
            ).status == FutureStatus.FAILED
            fenced_state = await server.retrieve_future(fenced_opt, timeout=1.0)
            assert fenced_state.status == FutureStatus.FAILED
            assert "load_weights" in (fenced_state.error or "")
            assert (
                await server.retrieve_future(reload_req, timeout=1.0)
            ).status == FutureStatus.COMPLETE
            assert (
                await server.retrieve_future(recovered_req, timeout=1.0)
            ).status == FutureStatus.COMPLETE

            # 2) While b is mid-chunk, unload_model aborts remaining slices with
            # exactly one observer finish call.
            await _multi_datum_forward_backward(
                server, 1, model_id="b", datum_lengths=[4, 4, 4]
            )
            await slice_started.wait()

            unload_task = asyncio.create_task(server.unload_model("b"))
            await asyncio.sleep(0)
            release_slice.set()
            await asyncio.wait_for(unload_task, timeout=1.0)

            assert sum(1 for mid, _ in dispatched if mid == "b") == 1
            assert [
                status for req_id, status in finished_in_observer if req_id == "b:1"
            ] == [FutureStatus.FAILED]
        finally:
            await server.close()

    asyncio.run(run())


def test_consecutive_chunked_forward_backward_ops_all_complete_in_order() -> None:
    async def run() -> None:
        server = Engine(EchoExecutor(), max_forward_backward_tokens=8)
        await server.accept_model("a", {})
        await server.accept_model("b", {})
        try:
            # Each op has 3 datums * 4 tokens = 12 tokens -> sliced into [2, 1] datums.
            # Pipelining consecutive chunked ops plus optim_step must never coalesce
            # seq+1 chunk 0 into seq's final chunk batch and orphan seq as PENDING.
            req1 = await _multi_datum_forward_backward(
                server, 1, model_id="a", datum_lengths=[4, 4, 4]
            )
            req2 = await _multi_datum_forward_backward(
                server, 2, model_id="a", datum_lengths=[4, 4, 4]
            )
            req3 = await _multi_datum_forward_backward(
                server, 3, model_id="a", datum_lengths=[4, 4, 4]
            )
            opt = await server.optim_step(
                {"model_id": "a", "seq_id": 4, "adam_params": {}}
            )
            for req in (req1, req2, req3, opt):
                state = await server.retrieve_future(req, timeout=1.0)
                assert state.status == FutureStatus.COMPLETE
        finally:
            await server.close()

    asyncio.run(run())


def test_solo_step_advances_virtual_clock_for_arriving_clients() -> None:
    async def run() -> None:
        clock = [100.0]
        solo_started = asyncio.Event()
        release_solo = asyncio.Event()
        second_started = asyncio.Event()
        release_second = asyncio.Event()
        order: list[tuple[str, int]] = []

        class TimedExecutor(EchoExecutor):
            async def execute_forward_backward_batch(self, executions):
                item = executions[0]
                order.append(
                    (item.model_id, item.payload.data[0].model_input.to_ints()[0])
                )
                if len(order) == 1:
                    solo_started.set()
                    await release_solo.wait()
                    clock[0] += 150.0
                else:
                    if len(order) == 2:
                        second_started.set()
                        await release_second.wait()
                    clock[0] += 10.0
                return await super().execute_forward_backward_batch(executions)

        server = Engine(
            TimedExecutor(),
            max_forward_backward_batch=1,
            max_forward_backward_models=1,
            monotonic=lambda: clock[0],
        )
        await server.accept_model("heavy", {})
        try:
            await forward_backward(server, 1, model_id="heavy")
            await solo_started.wait()
            # Keep heavy backlogged across solo completion so the engine never hits
            # the idle transition before light arrives and submits work.
            for seq_id in (2, 3, 4):
                await forward_backward(server, seq_id, model_id="heavy")
            accept_task = asyncio.create_task(server.accept_model("light", {}))
            await asyncio.sleep(0)
            release_solo.set()
            await accept_task
            await second_started.wait()
            for seq_id in (1, 2, 3, 4):
                await forward_backward(server, seq_id, model_id="light")
            release_second.set()

            for req in ("heavy:4", "light:4"):
                state = await server.retrieve_future(req, timeout=1.0)
                assert state.status == FutureStatus.COMPLETE

            # Without solo virtual-clock advancement, light would start 150s behind
            # heavy and run all 4 ops back-to-back instead of interleaving 2 and 2.
            after_solo = [mid for mid, _ in order[1:]]
            assert after_solo[:4].count("heavy") == 2
            assert after_solo[:4].count("light") == 2
        finally:
            await server.close()

    asyncio.run(run())
