"""Mini context parallelism on the existing, pinned Mini runtime."""

from .image_dependencies import ignore_config_source
from .inkling2_mini_image import trainer_runtime_image

MILES_COMMIT = "969e86dfaf5d34ba01cb098d9472435fe4a6f129"

trainer_image = trainer_runtime_image.run_commands(
    "git -C /root/miles fetch --depth=1 https://github.com/modal-projects/miles.git "
    + MILES_COMMIT
    + " && git -C /root/miles checkout --detach "
    + MILES_COMMIT,
).add_local_python_source("spindle", ignore=ignore_config_source)
