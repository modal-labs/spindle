"""SGLang worker entrypoint. The frontend never imports this GPU-only module."""

import json
import logging
import os
import sys
from inspect import signature

from sglang.launch_server import run_server
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import kill_process_tree

from spindle.inference.serving import server_arguments
from spindle.startup_timing import timeline


def main():
    timeline("sampler-sglang").mark("sglang_imports_done")
    load_plugins()
    options = json.loads(sys.argv[2])
    args = ServerArgs(
        model_path=sys.argv[1],
        host="127.0.0.1",
        port=8001,
        **server_arguments(options, signature(ServerArgs).parameters),
    )
    logging.basicConfig(level=args.log_level.upper())
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
