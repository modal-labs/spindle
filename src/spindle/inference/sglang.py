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

from spindle.startup_timing import timeline


def main():
    timeline("sampler-sglang").mark("sglang_imports_done")
    load_plugins()
    options = json.loads(sys.argv[2])
    if key := os.environ.get("SPINDLE_SGLANG_ADMIN_KEY"):
        options["admin_api_key"] = key
    parameters = signature(ServerArgs).parameters
    if "attn_dp_size" in options and "attn_dp_size" not in parameters:
        attention = options.pop("attn_dp_size")
        if attention > 1:
            options.update(dp_size=attention, enable_dp_attention=True)
    # SGLang replaces this backend for some models unless it parsed the flag itself.
    marker = "_moe_a2a_backend_explicitly_set"
    if "moe_a2a_backend" in options and marker in parameters:
        options[marker] = True
    args = ServerArgs(
        model_path=sys.argv[1],
        host="127.0.0.1",
        port=8001,
        **options,
    )
    logging.basicConfig(level=args.log_level.upper())
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
