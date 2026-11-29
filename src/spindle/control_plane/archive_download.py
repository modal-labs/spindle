"""Scoped bearer URLs for streaming completed archive files."""

import asyncio
import base64
import hashlib
import hmac
import json
import os
import secrets
import stat
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse

from spindle.checkpoint_archives import ARCHIVE_DIRECTORY
from spindle.providers.contracts import KeyValueStore

ARCHIVE_ROUTE = "/api/v1/checkpoint_archives"
_KEY = "checkpoint_archive:signing-key"


def _signature(secret: object, payload: bytes) -> bytes:
    return (
        hmac.digest(bytes.fromhex(str(secret)), payload, hashlib.sha256).hex().encode()
    )


async def signed_archive(
    kv: KeyValueStore, path: Path, expires: int, base_url: str
) -> dict[str, object]:
    secret = await kv.get(_KEY)
    if secret is None:
        secret = (await kv.put_if_absent(_KEY, secrets.token_hex(32))).value
    payload = base64.urlsafe_b64encode(
        json.dumps([str(path), expires]).encode()
    ).rstrip(b"=")
    signature = _signature(secret, payload).decode()
    return {
        "url": f"{base_url.rstrip('/')}{ARCHIVE_ROUTE}/{payload.decode()}.{signature}",
        "expires": datetime.fromtimestamp(expires, UTC),
    }


def archive_download_app(
    kv: Callable[[], KeyValueStore],
    *,
    clock: Callable[[], float] = time.time,
    reload: Callable[[Path], Awaitable[None]] | None = None,
) -> FastAPI:
    app = FastAPI(openapi_url=None)

    async def open_archive(token: str) -> AsyncIterator[FileResponse]:
        payload, _, signature = token.encode().partition(b".")
        secret = await kv().get(_KEY)
        if not secret or not hmac.compare_digest(
            _signature(secret, payload), signature
        ):
            raise HTTPException(403, "Invalid archive token")
        name, expires = json.loads(
            base64.urlsafe_b64decode(payload + b"=" * (-len(payload) % 4))
        )
        if expires <= clock():
            raise HTTPException(410, "Archive URL expired")
        path = Path(name)
        if path.parent.name != ARCHIVE_DIRECTORY or path.suffix != ".tar":
            raise HTTPException(403, "Invalid archive path")
        if reload is not None:
            await reload(path)
        try:
            if await asyncio.to_thread(path.resolve) != path:
                raise FileNotFoundError
            file = await asyncio.to_thread(path.open, "rb")
        except FileNotFoundError:
            raise HTTPException(404, "Archive no longer exists") from None
        try:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise HTTPException(404, "Archive no longer exists")
            response = FileResponse(
                f"/proc/self/fd/{file.fileno()}",
                stat_result=info,
                media_type="application/x-tar",
                filename="checkpoint.tar",
                headers={
                    "Content-Encoding": "identity",
                    "Cache-Control": "private, no-store",
                },
            )
            response.chunk_size = 1024 * 1024
            yield response
        finally:
            file.close()

    @app.api_route("/{token}", methods=["HEAD", "GET"])
    async def download(
        file: Annotated[FileResponse, Depends(open_archive)],
    ) -> FileResponse:
        return file

    return app
