from pathlib import Path

from spindle.deployment_cli import compile_configs

RECIPES = sorted(
    (Path(__file__).parents[1] / "examples/shared-server/recipes").glob("*.py")
)


def test_every_shared_server_recipe_compiles() -> None:
    configs = compile_configs(RECIPES)
    assert len({config.name for config in configs}) == len(RECIPES)
