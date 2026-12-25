"""Checks for backend options that would override Spindle-managed settings."""

from collections.abc import Iterable


def reject_managed_options(options, managed):
    if not isinstance(options, dict):
        raise ValueError("backend configuration must be a mapping")
    conflicts = options.keys() & managed
    if conflicts:
        raise ValueError(f"options managed by Spindle: {sorted(conflicts)}")


def runs_on_gb200(gpu: str | Iterable[str]) -> bool:
    """Return True for GB200 trainers and reject mixing arm64 GB200 with x86_64 GPUs."""
    raw = (gpu,) if isinstance(gpu, str) else tuple(gpu)
    families = {entry.split(":", 1)[0].strip().upper() for entry in raw}
    if "GB200" in families and families != {"GB200"}:
        raise ValueError(
            "trainer_gpu cannot mix GB200 with other GPU types: "
            "GB200 hosts are arm64 and require an arm64 trainer image"
        )
    return families == {"GB200"}
