"""Materialize a portable weights view beside its immutable checkpoint generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import tarfile
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from spindle.encoding import fingerprint
from spindle.inference.bulletin import PARAMETRIZATION_FILE, PEFT_FILES

ARCHIVE_DIRECTORY = ".spindle-archives"
FORMAT = "peft-pax-v2"
EXPORT_TIMEOUT_S = 3600
_IDENTITY_CACHE = ".source-identity.json"
_UNSUPPORTED_LORA_OPTIONS = (
    "use_dora",
    "use_rslora",
    "rank_pattern",
    "alpha_pattern",
)


@dataclass(frozen=True)
class ArchiveSource:
    directory: str
    generation: str
    sampler: bool = False
    definition_id: str | None = None
    base_model: str | None = None


def _digest(path: Path) -> str:
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def adapter_shapes(directory: Path) -> dict[str, list[int]]:
    # Frontends that only issue URLs do not need safetensors.
    from safetensors import safe_open

    with safe_open(
        directory / "adapter_model.safetensors", framework="numpy"
    ) as weights:
        return {name: weights.get_slice(name).get_shape() for name in weights.keys()}


def _adapter_digests(directory: Path, manifest: dict | None) -> dict[str, str]:
    names = list(PEFT_FILES)
    if (directory / PARAMETRIZATION_FILE).exists() or (
        manifest and PARAMETRIZATION_FILE in manifest
    ):
        names.append(PARAMETRIZATION_FILE)
    expected = {}
    for name in names:
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or invalid adapter file: {name}")
        if manifest is None or (name == PARAMETRIZATION_FILE and name not in manifest):
            expected[name] = _digest(path)
        else:
            try:
                expected[name] = manifest[name]["sha256"]
            except (KeyError, TypeError):
                raise ValueError("Invalid sampler snapshot manifest") from None
    return expected


def _valid_target_modules(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and bool(item.strip()) for item in value)
    )


def _portable(directory: Path) -> bool:
    config_path = directory / "adapter_config.json"
    try:
        config = json.loads(config_path.read_bytes())
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        return False
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        return False
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha <= 0
    ):
        return False
    if not _valid_target_modules(config.get("target_modules")):
        return False
    dropout = config.get("lora_dropout")
    if dropout is not None and (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not math.isfinite(dropout)
        or dropout < 0
        or dropout >= 1
    ):
        return False
    if any(config.get(option) for option in _UNSUPPORTED_LORA_OPTIONS):
        return False

    try:
        shapes = adapter_shapes(directory)
    except Exception:
        return False
    if not shapes:
        return False
    lora_a: set[str] = set()
    lora_b: set[str] = set()
    for name, shape in shapes.items():
        if not name.startswith("base_model.model."):
            return False
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            return False
        if (
            ".experts." in name
            and not name.split(".experts.", 1)[1].split(".", 1)[0].isdecimal()
        ):
            return False
        if name.endswith(".lora_A.weight"):
            if shape[0] != rank:
                return False
            lora_a.add(name.removesuffix(".lora_A.weight"))
        elif name.endswith(".lora_B.weight"):
            if shape[1] != rank:
                return False
            lora_b.add(name.removesuffix(".lora_B.weight"))
        else:
            return False
    return bool(lora_a) and lora_a == lora_b


def validate_checkpoint_format(
    pinned: Path,
    metadata: Mapping[str, object],
    *,
    sampler: bool,
    has_adapter: bool,
    has_converter: bool,
) -> None:
    """Reject unsupported checkpoint formats with actionable guidance before conversion."""
    if sampler:
        if not has_converter:
            raise ValueError(
                "This sampler snapshot requires conversion to portable PEFT"
            )
        return

    saved_format = metadata.get("checkpoint_format")
    backend = metadata.get("backend")
    parameterization = metadata.get("parameterization")
    param_type = (
        parameterization.get("type") if isinstance(parameterization, Mapping) else None
    )
    miles_dir = pinned / "miles"
    has_adapter_state = (miles_dir / "adapter_state").is_dir()
    has_parametrization = (miles_dir / PARAMETRIZATION_FILE).is_file()

    if saved_format == "miles_torch_dist" or (
        not has_adapter
        and miles_dir.is_dir()
        and not has_adapter_state
        and ((miles_dir / ".metadata").is_file() or any(miles_dir.glob("*.distcp")))
    ):
        raise ValueError(
            "Checkpoints in the legacy miles_torch_dist format cannot be exported as "
            "portable PEFT archives; restore on a Miles v0.1.x trainer and save a "
            "sampler checkpoint with save_weights_for_sampler, or copy the checkpoint "
            "directly from the checkpoints volume."
        )
    if param_type == "full":
        raise ValueError(
            "Full-parameter checkpoints cannot be exported as portable PEFT archives; "
            "copy the checkpoint directly from the checkpoints volume."
        )
    if saved_format == "miles_adapter_state":
        if not (has_adapter_state and has_parametrization):
            raise ValueError(
                "Incomplete miles_adapter_state checkpoint: missing adapter_state or "
                f"{PARAMETRIZATION_FILE}"
            )
        if not has_converter:
            raise ValueError("This checkpoint requires conversion to portable PEFT")
        return
    if backend == "megatron" or any(pinned.glob("checkpoint_*.pt")):
        raise ValueError(
            "Megatron rank-local training checkpoints cannot be exported as portable "
            "PEFT archives; save a sampler checkpoint with save_weights_for_sampler "
            "or copy the checkpoint directly from the checkpoints volume."
        )
    if isinstance(saved_format, str) and saved_format:
        raise ValueError(
            f"Unsupported checkpoint format for PEFT archive export: {saved_format}"
        )
    if has_adapter or (has_adapter_state and has_parametrization):
        if not has_converter:
            raise ValueError("This checkpoint has no portable LoRA weights")
        return
    raise ValueError(
        "This checkpoint has no portable LoRA weights; save a sampler checkpoint with "
        "save_weights_for_sampler or copy the checkpoint directly from the "
        "checkpoints volume."
    )


class _VerifiedReader:
    def __init__(self, file: BinaryIO) -> None:
        self.file = file
        self.digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        chunk = self.file.read(size)
        self.digest.update(chunk)
        return chunk


def _write_tar(target: Path, peft: Path, expected: dict[str, str]) -> None:
    with tarfile.open(
        target, "w", format=tarfile.PAX_FORMAT, copybufsize=1024 * 1024
    ) as tar:
        for name in PEFT_FILES:
            path = peft / name
            with path.open("rb") as member:
                before = os.fstat(member.fileno())
                if path.is_symlink() or not stat.S_ISREG(before.st_mode):
                    raise ValueError("Invalid adapter file")
                info = tarfile.TarInfo(name)
                info.size = before.st_size
                if expected:
                    reader = _VerifiedReader(member)
                    tar.addfile(info, reader)
                    if reader.digest.hexdigest() != expected[name]:
                        raise ValueError(
                            "Checkpoint contents do not match their digest"
                        )
                else:
                    tar.addfile(info, member)
        tar.addfile(tarfile.TarInfo("checkpoint_complete"))


def _verify_generation(pinned: Path, source: ArchiveSource) -> dict[str, object]:
    marker = "snapshot.json" if source.sampler else "metadata.json"
    metadata = json.loads((pinned / marker).read_bytes())
    if not isinstance(metadata, dict):
        raise ValueError("Invalid checkpoint metadata")
    if source.sampler:
        if metadata.get("ref") != source.generation:
            raise ValueError("Snapshot version does not match the named checkpoint")
    elif fingerprint("metadata", metadata) != source.generation:
        raise FileNotFoundError("Checkpoint replaced")
    return metadata


def _legacy_miles_identity(
    pinned: Path, cache: Path
) -> tuple[object, dict[str, object] | None]:
    miles = pinned / "miles"
    files = sorted(
        (file for file in miles.rglob("*") if file.is_file()),
        key=lambda file: str(file.relative_to(pinned)),
    )
    stat_sig: list[list[object]] = []
    for file in files:
        info = file.stat()
        stat_sig.append([str(file.relative_to(pinned)), info.st_size, info.st_mtime_ns])
    meta_digests: dict[str, str] = {}
    for candidate in (
        miles / PARAMETRIZATION_FILE,
        miles / "adapter_state" / ".metadata",
    ):
        if candidate.is_file() and not candidate.is_symlink():
            meta_digests[str(candidate.relative_to(pinned))] = _digest(candidate)

    record_path = cache / _IDENTITY_CACHE
    if record_path.is_file() and not record_path.is_symlink():
        try:
            cached = json.loads(record_path.read_bytes())
        except (OSError, ValueError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("stat") == stat_sig
            and cached.get("meta") == meta_digests
            and isinstance(cached.get("identity"), dict)
        ):
            return cached["identity"], None

    identity = {str(file.relative_to(pinned)): _digest(file) for file in files}
    return identity, {"stat": stat_sig, "meta": meta_digests, "identity": identity}


def _archive_valid(archive: Path, manifest_path: Path, key: str) -> bool:
    if (
        not archive.is_file()
        or archive.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.is_symlink()
    ):
        return False
    try:
        manifest = json.loads(manifest_path.read_bytes())
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict):
        return False
    size = manifest.get("size")
    digest = manifest.get("sha256")
    if (
        manifest.get("format") != FORMAT
        or manifest.get("key") != key
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size <= 0
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        return False
    try:
        return archive.stat().st_size == size and _digest(archive) == digest
    except OSError:
        return False


def _clean_staging(cache: Path, *, all_entries: bool) -> None:
    if not cache.is_dir() or cache.is_symlink():
        return
    cutoff = time.time() - EXPORT_TIMEOUT_S
    for entry in cache.glob(".building-*"):
        try:
            info = entry.lstat()
            if not all_entries and info.st_mtime >= cutoff:
                continue
            if stat.S_ISDIR(info.st_mode):
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
        except FileNotFoundError:
            pass


def _write_atomic_text(cache: Path, name: str, text: str) -> None:
    temp = cache / f".building-{uuid.uuid4().hex}"
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, cache / name)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _publish_archive(
    cache: Path,
    archive_name: str,
    local_tar: Path,
    manifest: dict[str, object],
    identity_cache: dict[str, object] | None,
) -> None:
    cache.mkdir(exist_ok=True)
    archive = cache / archive_name
    manifest_name = f"{archive_name}.json"
    if (
        cache.is_symlink()
        or archive.is_symlink()
        or (cache / manifest_name).is_symlink()
    ):
        raise ValueError("Invalid archive cache")

    temp_tar = cache / f".building-{uuid.uuid4().hex}.tar"
    try:
        shutil.copyfile(local_tar, temp_tar)
        os.replace(temp_tar, archive)
    except BaseException:
        temp_tar.unlink(missing_ok=True)
        raise
    _write_atomic_text(cache, manifest_name, json.dumps(manifest, sort_keys=True))
    if identity_cache is not None:
        _write_atomic_text(
            cache, _IDENTITY_CACHE, json.dumps(identity_cache, sort_keys=True)
        )
    for previous in cache.glob("peft-pax-*.tar"):
        if previous.name != archive_name:
            previous.unlink(missing_ok=True)
    for previous_meta in cache.glob("peft-pax-*.tar.json"):
        if previous_meta.name != manifest_name:
            previous_meta.unlink(missing_ok=True)
    _clean_staging(cache, all_entries=True)


def materialize_archive(
    source: ArchiveSource,
    *,
    convert: Callable[[Path, Path], None] | None = None,
    conversion_key: Callable[[Path], object] | object | None = None,
    serialized: bool = False,
    work_dir: Path | None = None,
    before_publish: Callable[[], None] | None = None,
) -> Path:
    directory = Path(source.directory)
    if directory.resolve() != directory:
        raise ValueError("Invalid checkpoint directory")

    with ExitStack() as staging_stack:
        staging = Path(
            staging_stack.enter_context(
                tempfile.TemporaryDirectory(
                    dir=work_dir,
                    prefix="spindle-export-",
                    ignore_cleanup_errors=True,
                )
            )
        )
        local_tar = staging / "archive.tar"
        identity_cache: dict[str, object] | None = None
        archive_name = ""
        manifest: dict[str, object] = {}

        with ExitStack() as read_stack:
            fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
            read_stack.callback(os.close, fd)
            # A replacement must never redirect an in-flight converter to a new generation.
            pinned = Path(f"/proc/self/fd/{fd}")
            if not serialized:
                # fcntl is unavailable on Windows hosts that submit Modal deployments.
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)

            metadata = _verify_generation(pinned, source)
            has_adapter = all((pinned / name).is_file() for name in PEFT_FILES)
            files_manifest: dict[str, object] | None = None
            if source.sampler:
                if not has_adapter:
                    raise FileNotFoundError("Incomplete sampler snapshot")
                raw_files = metadata.get("files")
                if not isinstance(raw_files, dict):
                    raise ValueError("Invalid sampler snapshot manifest")
                files_manifest = raw_files
            expected = _adapter_digests(pinned, files_manifest) if has_adapter else {}
            direct = has_adapter and _portable(pinned)
            if not direct:
                validate_checkpoint_format(
                    pinned,
                    metadata,
                    sampler=source.sampler,
                    has_adapter=has_adapter,
                    has_converter=convert is not None,
                )
            cache = pinned / ARCHIVE_DIRECTORY
            if cache.is_symlink():
                raise ValueError("Invalid archive cache")

            identity = expected or metadata.get("capture_id")
            if not identity:
                # Older DCP checkpoints predate capture IDs.
                identity, identity_cache = _legacy_miles_identity(pinned, cache)
            extra_key = None
            if not direct and conversion_key is not None:
                extra_key = (
                    conversion_key(pinned)
                    if callable(conversion_key)
                    else conversion_key
                )
            key = fingerprint(
                FORMAT, [source.generation, source.base_model, identity, extra_key]
            )
            archive_name = f"{FORMAT}-{key}.tar"
            archive = cache / archive_name
            manifest_path = cache / f"{archive_name}.json"
            if archive.is_symlink() or manifest_path.is_symlink():
                raise ValueError("Invalid archive cache")

            if cache.is_dir():
                _clean_staging(cache, all_entries=not serialized)
            if _archive_valid(archive, manifest_path, key):
                if not os.path.samestat(os.fstat(fd), directory.stat()):
                    raise FileNotFoundError("Checkpoint replaced")
                return directory / ARCHIVE_DIRECTORY / archive_name

            if not serialized and before_publish is None:
                cache.mkdir(exist_ok=True)
            peft = pinned
            if not direct:
                assert convert is not None
                peft = staging / "peft"
                for name, digest in expected.items():
                    if (pinned / name).is_symlink() or _digest(pinned / name) != digest:
                        raise ValueError(
                            "Checkpoint contents do not match their digest"
                        )
                convert(pinned, peft)
            _write_tar(local_tar, peft, expected if direct else {})
            manifest = {
                "format": FORMAT,
                "key": key,
                "size": local_tar.stat().st_size,
                "sha256": _digest(local_tar),
            }
            if not os.path.samestat(os.fstat(fd), directory.stat()):
                raise FileNotFoundError("Checkpoint replaced")
            if before_publish is None:
                _publish_archive(
                    cache, archive_name, local_tar, manifest, identity_cache
                )
                if not os.path.samestat(os.fstat(fd), directory.stat()):
                    raise FileNotFoundError("Checkpoint replaced")
                return directory / ARCHIVE_DIRECTORY / archive_name

        # Close all volume descriptors before reloading so Modal Volumes v2 reload succeeds.
        before_publish()
        with ExitStack() as publish_stack:
            fd2 = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
            publish_stack.callback(os.close, fd2)
            pinned2 = Path(f"/proc/self/fd/{fd2}")
            _verify_generation(pinned2, source)
            _publish_archive(
                pinned2 / ARCHIVE_DIRECTORY,
                archive_name,
                local_tar,
                manifest,
                identity_cache,
            )
            if not os.path.samestat(os.fstat(fd2), directory.stat()):
                raise FileNotFoundError("Checkpoint replaced")
        return directory / ARCHIVE_DIRECTORY / archive_name
