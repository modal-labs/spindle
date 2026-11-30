"""Scoped bearer URLs for streaming completed archive files."""

import asyncio
import base64
import binascii
import errno
import hashlib
import hmac
import json
import os
import secrets
import stat
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, BinaryIO

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse

from spindle.checkpoint_archives import ARCHIVE_DIRECTORY
from spindle.providers.contracts import KeyValueStore

ARCHIVE_ROUTE = "/api/v1/checkpoint_archives"
_KEY = "checkpoint_archive:signing-key"
_HEX_BYTES = frozenset(b"0123456789abcdef")


def _signature(secret: object, payload: bytes) -> bytes:
    return (
        hmac.digest(bytes.fromhex(str(secret)), payload, hashlib.sha256).hex().encode()
    )


def _valid_token_syntax(token: str) -> tuple[bytes, bytes] | None:
    try:
        raw = token.encode("ascii")
    except UnicodeEncodeError:
        return None
    payload, separator, signature = raw.partition(b".")
    if (
        not separator
        or not payload
        or len(signature) != 64
        or any(byte not in _HEX_BYTES for byte in signature)
    ):
        return None
    return payload, signature


def _resolve_root_and_parts(
    path: Path,
    allowed_roots: Sequence[str | Path] | None,
) -> tuple[Path, tuple[str, ...]] | None:
    if (
        not path.is_absolute()
        or ".." in path.parts
        or "." in path.parts
        or path.parent.name != ARCHIVE_DIRECTORY
        or path.suffix != ".tar"
    ):
        return None
    if allowed_roots is not None:
        for candidate in allowed_roots:
            root = Path(candidate).resolve()
            if path.is_relative_to(root):
                parts = path.relative_to(root).parts
                if len(parts) >= 2:
                    return root, parts
        return None
    parts = path.parts[1:]
    return (Path("/"), parts) if len(parts) >= 2 else None


def _open_verified_archive(
    root: Path, parts: tuple[str, ...]
) -> tuple[BinaryIO, os.stat_result]:
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, dir_flags, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    try:
        info = os.fstat(file_fd)
        if not stat.S_ISREG(info.st_mode):
            raise FileNotFoundError
        return os.fdopen(file_fd, "rb"), info
    except BaseException:
        os.close(file_fd)
        raise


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
    allowed_roots: (
        Sequence[str | Path] | Callable[[], Sequence[str | Path]] | None
    ) = None,
) -> FastAPI:
    app = FastAPI(openapi_url=None)

    async def open_archive(token: str) -> AsyncIterator[FileResponse]:
        parsed = _valid_token_syntax(token)
        if parsed is None:
            raise HTTPException(403, "Invalid archive token")
        payload, signature = parsed
        secret = await kv().get(_KEY)
        if not secret or not hmac.compare_digest(
            _signature(secret, payload), signature
        ):
            raise HTTPException(403, "Invalid archive token")
        try:
            decoded = json.loads(
                base64.urlsafe_b64decode(payload + b"=" * (-len(payload) % 4))
            )
            name, expires = decoded
        except (ValueError, TypeError, binascii.Error):
            raise HTTPException(403, "Invalid archive token") from None
        if (
            not isinstance(name, str)
            or isinstance(expires, bool)
            or not isinstance(expires, (int, float))
        ):
            raise HTTPException(403, "Invalid archive token")
        if expires <= clock():
            raise HTTPException(410, "Archive URL expired")
        path = Path(name)
        roots: Sequence[str | Path] | None = (
            allowed_roots() if callable(allowed_roots) else allowed_roots
        )
        target = _resolve_root_and_parts(path, roots)
        if target is None:
            raise HTTPException(403, "Invalid archive path")
        root, parts = target
        if reload is not None:
            await reload(path)
        try:
            file, info = await asyncio.to_thread(_open_verified_archive, root, parts)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise HTTPException(404, "Archive no longer exists") from None
            raise
        try:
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
