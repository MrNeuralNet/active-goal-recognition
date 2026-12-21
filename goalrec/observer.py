"""Bayesian observer over the actor's goal.

Simplifying assumption for the starter: the observer always knows the actor's position at the
start of each step (for example from a coarse tracker) but only sees which move it made when the
actor ends the step inside the sensed region. Dropping that assumption (a belief over position as
well as goal) is a natural next step.
"""
import numpy as np

from .actor import move_probabilities
from .world import MOVES, Cell, GridWorld


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


class Observer:
    def __init__(self, world: GridWorld, beta: float = 2.0, prior: np.ndarray | None = None):
        self.world, self.beta = world, beta
        n = len(world.goals)
        self.posterior = np.full(n, 1.0 / n) if prior is None else np.asarray(prior, float)

    def outcome_likelihoods(self, pos: Cell, region: set[Cell]) -> dict[object, np.ndarray]:
        """For each possible observation, the likelihood under each goal.

        An observation is the next cell if it lies in the region, otherwise the token "unseen".
        """
        out: dict[object, np.ndarray] = {}
        for gi, goal in enumerate(self.world.goals):
            probs = move_probabilities(self.world, pos, goal, self.beta)
            for m, p in zip(MOVES, probs):
                nxt = self.world.step(pos, m)
                key = nxt if nxt in region else "unseen"
                out.setdefault(key, np.zeros(len(self.world.goals)))[gi] += p
        return out

    def update(self, pos: Cell, region: set[Cell], observation) -> None:
        like = self.outcome_likelihoods(pos, region)[observation]
        post = self.posterior * like
        self.posterior = post / post.sum() if post.sum() > 0 else self.posterior

    def expected_entropy(self, pos: Cell, region: set[Cell]) -> float:
        total = 0.0
        for like in self.outcome_likelihoods(pos, region).values():
            joint = self.posterior * like
            p_obs = joint.sum()
            if p_obs > 0:
                total += p_obs * entropy(joint / p_obs)
        return total

    def best_guess(self) -> int:
        return int(np.argmax(self.posterior))
