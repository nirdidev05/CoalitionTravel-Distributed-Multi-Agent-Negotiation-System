"""Template pools: which phrasings each split may use.

Every phrasing bank is cut by index into train / val / test roles. Training uses train
phrasings only; validation uses train + val; test uses test phrasings only, which the
model has never seen. This is how "unseen formulations" are measured (and how the quality
report proves it: the template ids used by test and train are disjoint).
"""

from collections.abc import Sequence
from random import Random

ROLE_CYCLE = ("train", "train", "train", "test", "train", "train", "val", "train", "test", "train")
ALLOWED = {
    "train": {"train"},
    "validation": {"train", "val"},
    "test": {"test"},
}
MIN_BANK = 4


def role_of(index: int) -> str:
    return ROLE_CYCLE[index % len(ROLE_CYCLE)]


class Pools:
    """Draws phrasings for one example and records which templates were used."""

    def __init__(self, split: str):
        if split not in ALLOWED:
            raise ValueError(f"unknown split {split!r}")
        self.split = split
        self.used: list[str] = []

    def indices(self, size: int) -> list[int]:
        return [i for i in range(size) if role_of(i) in ALLOWED[self.split]]

    def pick(self, bank_id: str, bank: Sequence, rng: Random):
        if len(bank) < MIN_BANK:
            raise ValueError(f"phrasing bank {bank_id!r} has {len(bank)} entries (< {MIN_BANK})")
        allowed = self.indices(len(bank))
        if not allowed:
            raise ValueError(f"phrasing bank {bank_id!r} has no entry for split {self.split!r}")
        index = rng.choice(allowed)
        self.used.append(f"{bank_id}#{index}")
        return bank[index]

    def pick_value(self, bank_id: str, values: Sequence, rng: Random):
        """Like pick, for value pools (places, suppliers): no template id is recorded."""
        if not values:
            raise ValueError(f"empty value pool {bank_id!r}")
        return rng.choice(values)
