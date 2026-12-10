"""Deterministic construction of the three splits."""

from collections import Counter
from random import Random

from .contract import MAX_INPUT_CHARS
from .core import Example, Unsatisfied, assemble, normalise
from .lexicon import REFERENCE_DATES
from .registry import RECIPES, Recipe, plan_counts

# The seed keeps its v0.2.0 name on purpose: every example is drawn from it, so renaming it would
# regenerate the whole dataset. The version of the dataset is ``export.VERSION``.
SEED = "coalitiontravel-finetuning-v0.2.0"
MAX_ATTEMPTS = 400
ENGLISH_RATE = 0.18
SPLITS = ("train", "validation", "test")
ID_PREFIX = {"train": "train", "validation": "val", "test": "test"}


class BuildError(RuntimeError):
    pass


def build_example(recipe: Recipe, split: str, index: int, seen: set, stats: dict) -> Example:
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        rng = Random(f"{SEED}:{split}:{recipe.name}:{index}:{attempt}")
        rng.example_index = index
        ref = rng.choice(REFERENCE_DATES[split])
        lang = "en" if ("en" in recipe.langs and rng.random() < ENGLISH_RATE) else "fr"
        try:
            sc, plan, ref = recipe.build(rng, split, ref, lang)
            example = assemble(rng, split, recipe.category, recipe.name, ref, lang, sc, plan)
        except Unsatisfied as exc:
            stats["unsatisfied"][recipe.name] += 1
            last = exc
            continue
        except (ValueError, KeyError, AssertionError, TypeError, IndexError) as exc:
            stats["errors"][f"{recipe.name} {type(exc).__name__}: {str(exc)[:100]}"] += 1
            last = exc
            continue
        key = normalise(example.text)
        if key in seen:
            stats["duplicates"][recipe.name] += 1
            continue
        if not example.text.strip() or len(example.text) > MAX_INPUT_CHARS:
            continue
        seen.add(key)
        stats["attempts"][recipe.name] += attempt + 1
        return example
    raise BuildError(f"{recipe.name} #{index} in {split}: no valid example ({last!r})")


def build_all() -> tuple[dict[str, list[Example]], dict]:
    stats = {
        "errors": Counter(),
        "unsatisfied": Counter(),
        "duplicates": Counter(),
        "attempts": Counter(),
    }
    seen: set[str] = set()
    result: dict[str, list[Example]] = {}
    for split in SPLITS:  # train first: later splits are deduplicated against it
        counts = plan_counts(split)
        examples = [
            build_example(recipe, split, index, seen, stats)
            for recipe in RECIPES
            for index in range(counts[recipe.name])
        ]
        Random(f"{SEED}:{split}:order").shuffle(examples)
        for number, example in enumerate(examples, start=1):
            example.id = f"{ID_PREFIX[split]}-{number:04d}"
        result[split] = examples
    return result, stats
