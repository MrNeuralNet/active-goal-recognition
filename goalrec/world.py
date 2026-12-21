"""An open grid world with candidate goals. Cells are (row, col)."""
from collections import deque

Cell = tuple[int, int]
MOVES: list[Cell] = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # up, down, left, right, stay


class GridWorld:
    def __init__(self, height: int, width: int, goals: list[Cell], walls: set[Cell] | None = None):
        self.height, self.width = height, width
        self.goals = list(goals)
        self.walls = set(walls or ())
        self.dist = {g: self._bfs(g) for g in self.goals}

    def free(self, c: Cell) -> bool:
        return 0 <= c[0] < self.height and 0 <= c[1] < self.width and c not in self.walls

    def step(self, c: Cell, move: Cell) -> Cell:
        n = (c[0] + move[0], c[1] + move[1])
        return n if self.free(n) else c

    def _bfs(self, goal: Cell) -> dict[Cell, int]:
        dist = {goal: 0}
        q = deque([goal])
        while q:
            c = q.popleft()
            for m in MOVES[:4]:
                n = self.step(c, m)
                if n not in dist:
                    dist[n] = dist[c] + 1
                    q.append(n)
        return dist
