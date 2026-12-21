"""Compare greedy information-gain sensing with random sensing."""
import numpy as np

from goalrec.experiment import run_episode
from goalrec.sensing import information_gain_policy, quadrant_regions, random_policy
from goalrec.world import GridWorld

world = GridWorld(8, 8, goals=[(0, 0), (0, 7), (7, 0), (7, 7)])
regions = quadrant_regions(world)
start = (4, 4)
EPISODES, STEPS = 200, 6

for name, policy in [("information gain", information_gain_policy), ("random", random_policy)]:
    beliefs, correct = [], 0
    for ep in range(EPISODES):
        out = run_episode(world, start, ep % len(world.goals), policy, regions, steps=STEPS, seed=ep)
        beliefs.append(out["belief_in_true_goal"])
        correct += out["correct"]
    mean_belief = np.mean(beliefs, axis=0)
    print(f"{name:<17} belief in true goal by step: "
          + " ".join(f"{b:.2f}" for b in mean_belief)
          + f" | correct guesses {correct / EPISODES:.0%}")
