from hashlib import sha256

import httpx

from .parallelism import SGLangParallelism


def read_rank_count(upstream_url: str, admin_key: str | None = None) -> int:
    response = httpx.get(
        f"{upstream_url.rstrip('/')}/server_info",
        headers={"Authorization": f"Bearer {admin_key}"} if admin_key else {},
        trust_env=False,
        timeout=30,
    )
    response.raise_for_status()
    info = response.json()
    if "tp_size" not in info or "dp_size" not in info:
        raise ValueError("SGLang /server_info did not report tp_size and dp_size")
    return SGLangParallelism.from_options(info).ranks


def apply_affinity(payload: dict, ranks: int) -> None:
    rank = payload.get("routed_dp_rank")
    if type(rank) is int and rank >= ranks:
        payload["routed_dp_rank"] = rank % ranks
    key = payload.get("routing_key")
    if ranks > 1 and isinstance(key, str) and key and "routed_dp_rank" not in payload:
        digest = sha256(key.encode()).digest()
        payload["routed_dp_rank"] = int.from_bytes(digest[:8], "big") % ranks
