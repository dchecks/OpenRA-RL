import heapq
import math
from collections.abc import Callable

from openra_env.bots.goal_bot.map_view import NEIGHBOURS, MapView, distance

STRAIGHT_COST = 100
DIAGONAL_COST = 141
LINE_SAMPLES_PER_CELL = 2


class Router:
    def __init__(self, view: MapView, source: tuple[int, int], blocked: set[tuple[int, int]], penalty: Callable[[tuple[int, int]], int]):
        self.view = view
        self.source = source
        self.blocked = blocked
        self.penalty = penalty
        self.costs = {source: 0}
        self.parents: dict[tuple[int, int], tuple[int, int]] = {}
        frontier = [(0, source)]
        while frontier:
            cost, cell = heapq.heappop(frontier)
            if cost > self.costs[cell]:
                continue
            for dx, dy in NEIGHBOURS:
                neighbour = (cell[0] + dx, cell[1] + dy)
                if not self.open(neighbour):
                    continue
                reached = cost + step_cost(dx, dy) + penalty(neighbour)
                if reached < self.costs.get(neighbour, math.inf):
                    self.costs[neighbour] = reached
                    self.parents[neighbour] = cell
                    heapq.heappush(frontier, (reached, neighbour))

    def open(self, cell: tuple[int, int]) -> bool:
        return self.view.inside(cell) and self.view.passable(cell) and cell not in self.blocked

    def reaches(self, cell: tuple[int, int]) -> bool:
        return cell in self.costs

    def nearest(self, cell: tuple[int, int]) -> tuple[int, int]:
        return min(self.costs, key=lambda reached: (distance(reached, cell), self.costs[reached]))

    def entry(self, cell: tuple[int, int]) -> tuple[int, int] | None:
        if cell in self.costs:
            return cell
        around = [(cell[0] + dx, cell[1] + dy) for dx, dy in NEIGHBOURS]
        return min((option for option in around if option in self.costs), key=lambda option: self.costs[option], default=None)

    def path(self, cell: tuple[int, int]) -> list[tuple[int, int]]:
        cells = [cell]
        while cells[-1] != self.source:
            cells.append(self.parents[cells[-1]])
        return cells[::-1]

    def waypoints(self, path: list[tuple[int, int]], longest: float) -> list[tuple[int, int]]:
        points = []
        start = 0
        while start < len(path) - 1:
            end = start + 1
            while end + 1 < len(path) and distance(path[start], path[end + 1]) <= longest and self.straight(path, start, end + 1):
                end += 1
            points.append(path[end])
            start = end
        return points

    def straight(self, path: list[tuple[int, int]], start: int, end: int) -> bool:
        allowed = max(self.penalty(cell) for cell in path[start:end + 1])
        (x0, y0), (x1, y1) = path[start], path[end]
        samples = max(abs(x1 - x0), abs(y1 - y0)) * LINE_SAMPLES_PER_CELL
        line = {(math.floor(x0 + (x1 - x0) * step / samples + 0.5), math.floor(y0 + (y1 - y0) * step / samples + 0.5)) for step in range(samples + 1)}
        return all(self.open(cell) and self.penalty(cell) <= allowed for cell in line - {path[start], path[end]})


def step_cost(dx: int, dy: int) -> int:
    return DIAGONAL_COST if dx and dy else STRAIGHT_COST
