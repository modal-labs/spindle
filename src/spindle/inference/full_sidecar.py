from __future__ import annotations

import argparse
from pathlib import Path

from stitch.engines.sglang import SGLangEngine
from stitch.service import serve
from stitch.types import VersionRef

from .affinity import apply_affinity, read_rank_count
from .fft_bulletin import (
    FFTSnapshotBulletin,
    FFTSnapshotStore,
    PinnedFFTSnapshotStore,
)


class AffinityEngine(SGLangEngine):
    def __init__(self, upstream_url: str, ranks: int) -> None:
        super().__init__(upstream_url, delta_update_mode="cpu")
        self.ranks = ranks

    def stamp_request(self, request: dict, served: VersionRef) -> None:
        super().stamp_request(request, served)
        apply_affinity(request, self.ranks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--upstream-url", required=True)
    parser.add_argument("--bulletin-root", required=True)
    parser.add_argument("--bulletin-volume", default="")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pinned-version", type=int)
    parser.add_argument("--scoped-registry")
    args = parser.parse_args()

    refresh = None
    if args.bulletin_volume:
        import modal

        volume = modal.Volume.from_name(args.bulletin_volume, version=2)
        refresh = volume.reload
    bulletin = FFTSnapshotBulletin(
        Path(args.bulletin_root),
        refresh=refresh,
    )
    store = FFTSnapshotStore(bulletin, args.run_id)
    if args.pinned_version is not None:
        store = PinnedFFTSnapshotStore(
            bulletin,
            VersionRef(args.run_id, args.pinned_version),
        )
    engine = AffinityEngine(args.upstream_url, read_rank_count(args.upstream_url))
    if args.scoped_registry:
        import modal
        from .scoped_sidecar import AssignedSnapshotStore, serve_assigned

        registry = modal.Dict.from_name(args.scoped_registry)
        store = AssignedSnapshotStore(bulletin, args.run_id, registry)
        serve_assigned(
            store,
            engine,
            run_id=args.run_id,
            registry=registry,
            host=args.host,
            port=args.port,
        )
        return
    serve(
        store,
        engine,
        run_id=args.run_id,
        host=args.host,
        port=args.port,
        # SGLang's max_running_requests and max_queued_requests admit requests.
        proxy_max_connections=None,  # ty: ignore[invalid-argument-type]
    )


if __name__ == "__main__":
    main()
