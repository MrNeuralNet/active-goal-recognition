"""Sensor regions and policies for choosing which one to watch."""
import numpy as np

from .observer import Observer
from .world import Cell, GridWorld


def quadrant_regions(world: GridWorld) -> list[set[Cell]]:
    h2, w2 = world.height // 2, world.width // 2
    spans = [(0, h2, 0, w2), (0, h2, w2, world.width), (h2, world.height, 0, w2),
             (h2, world.height, w2, world.width)]
    return [{(r, c) for r in range(r0, r1) for c in range(c0, c1)} for r0, r1, c0, c1 in spans]


def information_gain_policy(observer: Observer, pos: Cell, regions: list[set[Cell]], rng) -> int:
    """Greedy one-step choice: the region with the lowest expected posterior entropy."""
    scores = [observer.expected_entropy(pos, r) for r in regions]
    best = np.flatnonzero(np.isclose(scores, min(scores)))
    return int(rng.choice(best))


def random_policy(observer: Observer, pos: Cell, regions: list[set[Cell]], rng) -> int:
    return int(rng.integers(len(regions)))
