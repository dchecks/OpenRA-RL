import base64
import math
from array import array
from functools import cached_property

from openra_env.models import OpenRAObservation

TERRAIN_CHANNEL = 0
RESOURCE_CHANNEL = 2
PASSABLE_CHANNEL = 3
FOG_CHANNEL = 4
EXPLORED = 0.5
VISIBLE = 1.0
NEIGHBOURS = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
CLEAR_TERRAIN = 2
ROAD_TERRAIN = 6
BUILDABLE_TERRAIN = (CLEAR_TERRAIN, ROAD_TERRAIN)


class Area:
    def __init__(self, center: tuple[int, int], radius: float):
        self.center = center
        self.radius = radius

    def distance_to(self, cell: tuple[int, int]) -> float:
        return distance(self.center, cell)


class OrePatch(Area):
    def __init__(self, cells: list[tuple[int, int]]):
        self.cells = cells
        center = (round(sum(x for x, _ in cells) / len(cells)), round(sum(y for _, y in cells) / len(cells)))
        super().__init__(center, max(distance(center, cell) for cell in cells))


class MapView:
    def __init__(self, obs: OpenRAObservation):
        self.width = obs.map_info.width
        self.height = obs.map_info.height
        self.channels = obs.spatial_channels
        self.encoded = obs.spatial_map

    @cached_property
    def data(self) -> array:
        values = array("f")
        values.frombytes(base64.b64decode(self.encoded))
        return values

    def inside(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def value(self, cell: tuple[int, int], channel: int) -> float:
        return self.data[(cell[1] * self.width + cell[0]) * self.channels + channel]

    def terrain(self, cell: tuple[int, int]) -> int:
        return int(self.value(cell, TERRAIN_CHANNEL))

    def resources(self, cell: tuple[int, int]) -> float:
        return self.value(cell, RESOURCE_CHANNEL)

    def passable(self, cell: tuple[int, int]) -> bool:
        return self.value(cell, PASSABLE_CHANNEL) > 0

    def buildable(self, cell: tuple[int, int]) -> bool:
        return self.terrain(cell) in BUILDABLE_TERRAIN and self.passable(cell)

    def explored(self, cell: tuple[int, int]) -> bool:
        return self.value(cell, FOG_CHANNEL) >= EXPLORED

    def visible(self, cell: tuple[int, int]) -> bool:
        return self.value(cell, FOG_CHANNEL) >= VISIBLE

    def ore_patches(self) -> list[OrePatch]:
        unvisited = {(x, y) for y in range(self.height) for x in range(self.width) if self.resources((x, y)) > 0}
        patches = []
        while unvisited:
            frontier = [unvisited.pop()]
            cells = []
            while frontier:
                cell = frontier.pop()
                cells.append(cell)
                for dx, dy in NEIGHBOURS:
                    neighbour = (cell[0] + dx, cell[1] + dy)
                    if neighbour in unvisited:
                        unvisited.remove(neighbour)
                        frontier.append(neighbour)
            patches.append(OrePatch(cells))
        return patches


def distance(first: tuple[int, int], second: tuple[int, int]) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])
