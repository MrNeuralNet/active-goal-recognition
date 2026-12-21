"""A noisily rational actor: softmax over how much each move reduces distance to its goal."""
import numpy as np

from .world import MOVES, Cell, GridWorld


def move_probabilities(world: GridWorld, pos: Cell, goal: Cell, beta: float = 2.0) -> np.ndarray:
    """P(move | pos, goal) for each move in MOVES. Higher beta = more rational."""
    d = world.dist[goal]
    gains = np.array([d[pos] - d[world.step(pos, m)] for m in MOVES], dtype=float)
    if pos == goal:
        gains = np.array([0.0 if m == (0, 0) else -1.0 for m in MOVES])  # prefer staying
    logits = beta * gains
    p = np.exp(logits - logits.max())
    return p / p.sum()


class Actor:
    def __init__(self, world: GridWorld, start: Cell, goal: Cell, beta: float = 2.0):
        self.world, self.pos, self.goal, self.beta = world, start, goal, beta

    def act(self, rng: np.random.Generator) -> tuple[Cell, Cell]:
        """Take one step. Returns (old position, new position)."""
        p = move_probabilities(self.world, self.pos, self.goal, self.beta)
        move = MOVES[rng.choice(len(MOVES), p=p)]
        old, self.pos = self.pos, self.world.step(self.pos, move)
        return old, self.pos
