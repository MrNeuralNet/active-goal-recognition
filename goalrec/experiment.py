"""Run one episode of an actor being watched by an observer."""
import numpy as np

from .actor import Actor
from .observer import Observer
from .world import Cell, GridWorld


def run_episode(world: GridWorld, start: Cell, goal_index: int, policy, regions,
                steps: int = 15, beta: float = 2.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    actor = Actor(world, start, world.goals[goal_index], beta)
    observer = Observer(world, beta)
    belief_in_true_goal = [float(observer.posterior[goal_index])]
    for _ in range(steps):
        region = regions[policy(observer, actor.pos, regions, rng)]
        old, new = actor.act(rng)
        observer.update(old, region, new if new in region else "unseen")
        belief_in_true_goal.append(float(observer.posterior[goal_index]))
    return {
        "belief_in_true_goal": belief_in_true_goal,
        "correct": observer.best_guess() == goal_index,
    }
