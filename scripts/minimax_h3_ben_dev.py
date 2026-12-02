"""The MiniMax-H3 recipe on this agent's own frontend, secrets and volumes in ben-dev.

    uv run spindle deploy scripts/minimax_h3_ben_dev.py
"""

from spindle.configs.minimax_h3_ref2va_lora import Config as Parent

PREFIX = "ro-spindle-minimax"


class Config(Parent):
    # Idle samplers cost an H200 each; release them quickly in this test setup.
    inference_scaledown_window_s = 60
    platform = {
        "frontend": PREFIX,
        "modal": {"environment": "ben-dev", "region": None},
        # ben-dev blocks unauthenticated URLs.
        "requires_proxy_auth": True,
        "secrets": {
            "api": f"{PREFIX}-api",
            # Placeholder tokens: they only reach HTTP sampler pools; H3 samples through Modal function calls.
            "sampler_proxy": f"{PREFIX}-proxy",
            "huggingface": "",
        },
        "storage": {
            "assets": f"{PREFIX}-assets",
            "checkpoints": f"{PREFIX}-checkpoints",
            "bulletin": f"{PREFIX}-bulletin",
        },
    }


config = Config()
