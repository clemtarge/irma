"""Selected architectures and training settings for each task and dataset."""

from copy import deepcopy
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def configuration(dataset, task, size):
    recipes = json.loads((ROOT / "configs/main.json").read_text())
    key = f"{task}/{dataset}"
    if key not in recipes:
        raise ValueError(f"Unknown task/dataset {key}; choose from {list(recipes)}")
    recipe = deepcopy(recipes[key])
    architecture = recipe.pop(size)
    recipe.pop("small" if size == "big" else "big")
    recipe.update(architecture, dataset=dataset, task=task, size=size)
    return recipe
