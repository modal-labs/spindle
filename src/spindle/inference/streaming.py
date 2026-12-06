from __future__ import annotations

from collections.abc import AsyncIterable, Awaitable, Callable

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

CLEANUP_TIMEOUT_SECONDS = 10.0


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
