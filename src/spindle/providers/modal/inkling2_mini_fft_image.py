"""Full-parameter Mini training on the pinned Mini runtime."""

from .image_dependencies import ignore_config_source
from .inkling2_mini_image import trainer_runtime_image

MILES_COMMIT = "e57c01c1cf6e38eb51000f0b71105c0a4402ec14"

trainer_image = trainer_runtime_image.run_commands(
    "git -C /root/miles fetch --depth=1 https://github.com/modal-projects/miles.git "
    + MILES_COMMIT
    + " && git -C /root/miles checkout --detach "
    + MILES_COMMIT,
).add_local_python_source("spindle", ignore=ignore_config_source)
