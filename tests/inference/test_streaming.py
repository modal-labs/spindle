import asyncio

import httpx
import pytest
from starlette.types import Receive, Scope, Send

from spindle.inference.streaming import STREAM_BUFFER_MESSAGES, StreamingASGITransport

START = {"type": "http.response.start", "status": 200, "headers": [(b"x-a", b"1")]}


def test_transport_delivers_chunks_before_the_app_finishes() -> None:
    async def run() -> None:
        release = asyncio.Event()

        async def app(scope: Scope, receive: Receive, send: Send) -> None:
            assert (scope["method"], scope["path"]) == ("POST", "/generate")
            assert scope["query_string"] == b"a=1"
            message = await receive()
            await send(START)
            await send(
                {
                    "type": "http.response.body",
                    "body": message["body"],
                    "more_body": True,
                }
            )
            await release.wait()
            await send({"type": "http.response.body", "body": b"end"})

        async with (
            httpx.AsyncClient(transport=StreamingASGITransport(app)) as client,
            client.stream(
                "POST", "http://sglang/generate?a=1", content=b"first"
            ) as response,
        ):
            assert response.headers["x-a"] == "1"
            chunks = response.aiter_bytes()
            assert await asyncio.wait_for(anext(chunks), 1) == b"first"
            release.set()
            assert [chunk async for chunk in chunks] == [b"end"]

    asyncio.run(run())


@pytest.mark.parametrize("started", [False, True])
def test_a_caller_that_leaves_disconnects_the_app_without_cancelling_it(
    started: bool,
) -> None:
    async def run() -> None:
        entered, aborted = asyncio.Event(), asyncio.Event()

        async def app(scope: Scope, receive: Receive, send: Send) -> None:
            await receive()
            if started:
                await send(START)
                await send(
                    {"type": "http.response.body", "body": b"a", "more_body": True}
                )
            entered.set()
            assert (await receive())["type"] == "http.disconnect"
            await send({"type": "http.response.body", "body": b"ignored"})
            aborted.set()

        transport = StreamingASGITransport(app)

        async def call() -> None:
            async with (
                httpx.AsyncClient(transport=transport) as client,
                client.stream("POST", "http://sglang/generate") as response,
            ):
                async for _ in response.aiter_bytes():
                    if started:
                        return

        caller = asyncio.create_task(call())
        await asyncio.wait_for(entered.wait(), 1)
        if not started:
            caller.cancel()
        await asyncio.wait([caller], timeout=1)
        await asyncio.wait_for(aborted.wait(), 1)
        await asyncio.sleep(0)
        assert not transport.running

    asyncio.run(run())


@pytest.mark.parametrize("responds", [False, True])
def test_app_failures_reach_the_caller_as_transport_errors(responds: bool) -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if responds:
            await send(START)
        raise RuntimeError("engine died")

    async def run() -> None:
        async with httpx.AsyncClient(transport=StreamingASGITransport(app)) as client:
            with pytest.raises(httpx.ReadError, match="engine died"):
                await client.post("http://sglang/generate")

    asyncio.run(run())


@pytest.mark.parametrize("stage", ["unstarted", "before headers", "after headers"])
def test_a_cancelled_app_ends_the_callers_wait(stage: str) -> None:
    async def run() -> None:
        entered = asyncio.Event()

        async def app(scope: Scope, receive: Receive, send: Send) -> None:
            if stage == "after headers":
                await send(START)
                await send(
                    {"type": "http.response.body", "body": b"a", "more_body": True}
                )
            entered.set()
            await asyncio.Event().wait()

        transport = StreamingASGITransport(app)
        received = []

        async def call() -> None:
            async with (
                httpx.AsyncClient(transport=transport) as client,
                client.stream("POST", "http://sglang/generate") as response,
            ):
                async for chunk in response.aiter_bytes():
                    received.append(chunk)

        caller = asyncio.create_task(call())
        while not transport.running:
            await asyncio.sleep(0)
        [task] = transport.running
        if stage != "unstarted":
            await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(httpx.ReadError, match="was cancelled"):
            await asyncio.wait_for(caller, 1)
        assert received == ([b"a"] if stage == "after headers" else [])
        assert entered.is_set() == (stage != "unstarted")
        assert task.cancelled()
        assert not transport.running

    asyncio.run(run())


@pytest.mark.parametrize("leaves", [False, True])
def test_a_slow_caller_holds_the_app_back(leaves: bool) -> None:
    async def run() -> None:
        total = 10 * STREAM_BUFFER_MESSAGES
        sent, finished = 0, asyncio.Event()

        async def app(scope: Scope, receive: Receive, send: Send) -> None:
            nonlocal sent
            await send(START)
            for index in range(total):
                more = index < total - 1
                await send(
                    {"type": "http.response.body", "body": b"a", "more_body": more}
                )
                sent += 1
            finished.set()

        transport = StreamingASGITransport(app)
        async with (
            httpx.AsyncClient(transport=transport) as client,
            client.stream("POST", "http://sglang/generate") as response,
        ):
            for _ in range(total):
                await asyncio.sleep(0)
            assert sent <= STREAM_BUFFER_MESSAGES
            if not leaves:
                assert len(await response.aread()) == total
        # An app blocked on a caller that left can still finish.
        await asyncio.wait_for(finished.wait(), 1)

    asyncio.run(run())
