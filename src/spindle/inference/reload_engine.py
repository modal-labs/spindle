"""Full-parameter updates for SGLang builds without staged weight updates."""

from __future__ import annotations

import asyncio
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from safetensors import safe_open
from stitch.engines.sglang import SGLangEngine, _raise_for_engine
from stitch.types import VersionManifest, VersionRef

from spindle.backends.megatron_runtime.fft.delta import apply_sparse_overwrite

_INDEX = "model.safetensors.index.json"


class ReloadSGLangEngine(SGLangEngine):
    """Apply each delta to the engine's local checkpoint, then reload it from disk."""

    def __init__(self, base_url: str, checkpoint_dir: str) -> None:
        super().__init__(base_url, delta_update_mode="cpu")
        self.checkpoint_dir = Path(checkpoint_dir)
        self._local_version: int | None = None
        self._tensors: dict[str, tuple[Path, int, int]] = {}
        key = os.environ.get("SPINDLE_SGLANG_ADMIN_KEY")
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None,
        action: str | None = None,
    ) -> None:
        async with httpx.AsyncClient(
            timeout=timeout, trust_env=False, headers=self._headers
        ) as client:
            response = await client.post(f"{self._base_url}{path}", json=payload)
        _raise_for_engine(response, action or path)

    async def _get(self, path: str, *, ok: tuple[int, ...] = (200,)) -> httpx.Response:
        async with httpx.AsyncClient(
            timeout=self._control_timeout, trust_env=False, headers=self._headers
        ) as client:
            response = await client.get(f"{self._base_url}{path}")
        if response.status_code not in ok:
            _raise_for_engine(response, path)
        return response

    async def initialize_update_destination(self, boot_version: int = 0) -> None:
        model_info = await self._get_json("/model_info")
        if str(model_info.get("weight_version")) != str(boot_version):
            raise RuntimeError(
                "sglang startup weight version does not match the sidecar: "
                f"expected {boot_version}, got {model_info.get('weight_version')}"
            )
        self._tensors = await asyncio.to_thread(_locate_tensors, self.checkpoint_dir)
        self._local_version = boot_version

    async def stage(self, manifest: VersionManifest, source_dir: str) -> None:
        self._validate_manifest(manifest)
        await asyncio.to_thread(
            self._apply_through, manifest.ref.version, Path(source_dir)
        )

    async def commit(
        self, manifest: VersionManifest, *, flush_cache: bool = False
    ) -> None:
        if self._local_version != manifest.ref.version:
            raise RuntimeError(
                f"local checkpoint is at v{self._local_version}, "
                f"not v{manifest.ref.version}"
            )
        await self._post(
            "/update_weights_from_disk",
            {
                "model_path": str(self.checkpoint_dir),
                "weight_version": str(manifest.ref.version),
                "flush_cache": flush_cache,
                "abort_all_requests": False,
            },
            timeout=self._weight_update_timeout,
            action="weight reload",
        )

    def _apply_through(self, target: int, source: Path) -> None:
        if self._local_version is None:
            raise RuntimeError("update destination is not initialized")
        for version in range(self._local_version + 1, target + 1):
            directory = (
                source
                if version == target
                else source.parent / VersionRef(None, version).identity
            )
            _apply_delta(directory, version, self._tensors)
            self._local_version = version


def _locate_tensors(checkpoint: Path) -> dict[str, tuple[Path, int, int]]:
    """Map each tensor name to its file and byte range."""
    weight_map = json.loads((checkpoint / _INDEX).read_text())["weight_map"]
    located = {}
    for filename in set(weight_map.values()):
        path = checkpoint / filename
        with path.open("rb") as handle:
            (header_size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_size))
        base = 8 + header_size
        for name, entry in header.items():
            if name != "__metadata__":
                start, end = entry["data_offsets"]
                located[name] = (path, base + start, end - start)
    return located


def _apply_delta(
    directory: Path, version: int, tensors: dict[str, tuple[Path, int, int]]
) -> None:
    index = json.loads((directory / _INDEX).read_text())
    metadata = index.get("metadata") or {}
    if (
        int(metadata.get("version", -1)) != version
        or int(metadata.get("base_version", -1)) != version - 1
        or metadata.get("delta_encoding") != "overwrite"
        or metadata.get("compression_format") != "zstd"
        or metadata.get("checksum_format") != "xxh3-128"
    ):
        raise ValueError(f"unsupported FFT delta metadata in {directory}")
    by_file: dict[str, list[str]] = {}
    for name, filename in (index.get("weight_map") or {}).items():
        by_file.setdefault(filename, []).append(name)

    def apply(name: str, compressed: np.ndarray, checksum: str) -> None:
        path, offset, size = tensors[name]
        target = np.memmap(
            path, dtype=np.uint8, mode="r+", offset=offset, shape=(size,)
        )
        apply_sparse_overwrite(
            target,
            compressed,
            checksum=checksum,
            identity=f"v{version}:{name}",
        )
        target.flush()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for filename, names in by_file.items():
            with safe_open(directory / filename, framework="numpy") as delta:
                checksums = delta.metadata() or {}
                for name in names:
                    if name not in tensors or name not in checksums:
                        raise ValueError(f"FFT delta v{version} has unknown {name!r}")
                    futures.append(
                        pool.submit(
                            apply, name, delta.get_tensor(name), checksums[name]
                        )
                    )
        for future in futures:
            future.result()
