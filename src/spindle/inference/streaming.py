from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable

import anyio
import httpx
from starlette.responses import StreamingResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CLEANUP_TIMEOUT_SECONDS = 10.0
STREAM_BUFFER_MESSAGES = 16


class ClosingStreamingResponse(StreamingResponse):
    """Runs cleanup even when the client leaves before the body starts."""

    def __init__(
        self,
        content: AsyncIterable[bytes],
        *,
        cleanup: Callable[[], Awaitable[None]],
        status_code: int = 200,
        media_type: str | None = None,
    ) -> None:
        super().__init__(content, status_code=status_code, media_type=media_type)
        self.cleanup = cleanup

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.move_on_after(CLEANUP_TIMEOUT_SECONDS, shield=True):
                aclose = getattr(self.body_iterator, "aclose", None)
                if aclose is not None:
                    await aclose()
                await self.cleanup()


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """Call an ASGI app in this process; httpx.ASGITransport buffers whole responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.running: set[asyncio.Task[None]] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = [await request.aread()]
        closed = asyncio.Event()
        sender, messages = anyio.create_memory_object_stream[Message](
            STREAM_BUFFER_MESSAGES
        )

        async def receive() -> Message:
            if body:
                return {"type": "http.request", "body": body.pop(), "more_body": False}
            await closed.wait()
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            # A caller that left closed the stream; receive() tells the app.
            with contextlib.suppress(anyio.BrokenResourceError):
                await sender.send(message)

        async def run() -> None:
            await self.app(scope, receive, send)

        async def next_message() -> Message:
            try:
                return await messages.receive()
            except anyio.EndOfStream:
                cancelled = task.cancelled()
                cause = None if cancelled else task.exception()
                reason = "was cancelled" if cancelled else "ended without a response"
                raise httpx.ReadError(
                    str(cause or f"the app {reason}"), request=request
                ) from cause

        async def chunks() -> AsyncGenerator[bytes]:
            more = True
            while more:
                message = await next_message()
                more = message.get("more_body", False)
                yield message.get("body", b"")

        def close() -> None:
            closed.set()
            messages.close()

        def finished(task: asyncio.Task[None]) -> None:
            self.running.discard(task)
            # Not in the task itself: one cancelled before it starts never runs.
            sender.close()
            if not task.cancelled():
                task.exception()

        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path.partition(b"?")[0],
            "query_string": request.url.query,
            "root_path": "",
            "headers": [(name.lower(), value) for name, value in request.headers.raw],
            "client": ("127.0.0.1", 0),
            "server": (request.url.host, request.url.port),
            "state": {},
        }
        # Like a socket server, a caller that leaves disconnects the app but does
        # not cancel it, so SGLang can abort the generation itself.
        task = asyncio.create_task(run())
        self.running.add(task)
        task.add_done_callback(finished)
        try:
            start = await next_message()
        except BaseException:
            close()
            raise
        return httpx.Response(
            start["status"],
            headers=start.get("headers", []),
            stream=_ClosingStream(chunks(), close),
        )


class _ClosingStream(httpx.AsyncByteStream):
    def __init__(
        self, chunks: AsyncGenerator[bytes], close: Callable[[], None]
    ) -> None:
        self.chunks = chunks
        self.close = close

    async def __aiter__(self) -> AsyncGenerator[bytes]:
        async for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.close()
        await self.chunks.aclose()
