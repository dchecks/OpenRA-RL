import heapq
import logging
import math
from collections.abc import Callable

from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import (
    AA_GUN, BARRACKS, CAMO_PILLBOX, CONSTRUCTION_YARD, FLAME_TOWER, ORE_REFINERY, PILLBOX, POWER_PLANT, RADAR_DOME, SAM_SITE, SERVICE_DEPOT, TECH_CENTER, TESLA_COIL, TURRET, WAR_FACTORY,
    Footprint, Refinery, Structure,
)
from openra_env.bots.goal_bot.map_view import NEIGHBOURS, MapView, OrePatch, distance
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

BEHIND_DISTANCE = 5
WAY_OUT_DISTANCE = 6
APPROACH_DISTANCE = 12
APPROACH_MERGE = 6
PATH_MARGIN = 2
ORE_REACH = 4
ORE_MARGIN = 2
ORE_CELLS_PER_REFINERY = 40
REFINERY_PLOTS = 4
NUKE_SPACING = 5
STRAIGHT_COST = 100
DIAGONAL_COST = 141
CLEARANCE = ((0, 0),) + NEIGHBOURS


class Route:
    def __init__(self, cells: list[tuple[int, int]], costs: list[int]):
        self.cells = cells
        self.costs = costs

    def length(self) -> float:
        return self.costs[0] / STRAIGHT_COST

    def point_within(self, reach: float) -> tuple[int, int]:
        return next(cell for cell, cost in zip(self.cells, self.costs) if cost <= reach * STRAIGHT_COST)


class Approach:
    def __init__(self, cell: tuple[int, int], route: Route):
        self.cell = cell
        self.routes = [route]


class Paths:
    def __init__(self, view: MapView, home: tuple[int, int]):
        self.home = home
        self.costs = {home: 0}
        frontier = [(0, home)]
        while frontier:
            cost, cell = heapq.heappop(frontier)
            if cost > self.costs[cell]:
                continue
            for dx, dy in NEIGHBOURS:
                neighbour = (cell[0] + dx, cell[1] + dy)
                reached = cost + step_cost(dx, dy)
                if view.inside(neighbour) and view.passable(neighbour) and reached < self.costs.get(neighbour, math.inf):
                    self.costs[neighbour] = reached
                    heapq.heappush(frontier, (reached, neighbour))

    def route(self, spawn: tuple[int, int]) -> Route:
        cells = [spawn]
        while cells[-1] != self.home:
            cell = cells[-1]
            steps = [(cell[0] + dx, cell[1] + dy) for dx, dy in NEIGHBOURS if self.costs.get((cell[0] + dx, cell[1] + dy), math.inf) + step_cost(dx, dy) == self.costs[cell]]
            cells.append(min(steps, key=lambda step: self.off_line(step, spawn)))
        return Route(cells, [self.costs[cell] for cell in cells])

    def off_line(self, cell: tuple[int, int], spawn: tuple[int, int]) -> int:
        return abs((cell[0] - self.home[0]) * (spawn[1] - self.home[1]) - (cell[1] - self.home[1]) * (spawn[0] - self.home[0]))


class BaseDesign:
    def __init__(self, obs: OpenRAObservation, intel: Intel):
        self.view = MapView(obs)
        self.home = intel.home
        self.radius = CONSTRUCTION_YARD.build_radius
        self.yard = (self.home[0] + CONSTRUCTION_YARD.offset[0], self.home[1] + CONSTRUCTION_YARD.offset[1])
        paths = Paths(self.view, self.home)
        self.travel = paths.costs
        routes = sorted((paths.route(spawn) for spawn in intel.enemy_spawns if spawn in paths.costs), key=lambda route: route.length())
        self.approaches = self.rank(routes)
        targets = [self.approach_cell(route) for route in routes] + [spawn for spawn in intel.enemy_spawns if spawn not in paths.costs]
        directions = [unit((x - self.home[0], y - self.home[1])) for x, y in targets]
        self.front = unit((sum(dx for dx, _ in directions), sum(dy for _, dy in directions)))
        self.behind = (self.home[0] - self.front[0] * BEHIND_DISTANCE, self.home[1] - self.front[1] * BEHIND_DISTANCE)
        self.way_out = (self.home[0] + self.front[0] * WAY_OUT_DISTANCE, self.home[1] + self.front[1] * WAY_OUT_DISTANCE)
        self.ground = {cell for cell in self.disc(self.radius) if self.view.buildable(cell)}
        ore_edge = {(x + dx, y + dy) for x, y in self.disc(self.radius + ORE_MARGIN) if self.view.resources((x, y)) > 0 for dx in range(-ORE_MARGIN, ORE_MARGIN + 1) for dy in range(-ORE_MARGIN, ORE_MARGIN + 1)}
        self.open_ground = self.ground - ore_edge
        self.region = {cell for cell in self.disc(self.radius + PATH_MARGIN) if self.view.passable(cell)}
        nearby = {patch: [cell for cell in patch.cells if distance(cell, self.home) <= self.radius + ORE_REACH] for patch in intel.ore_patches}
        self.ore: dict[OrePatch, list[tuple[int, int]]] = {patch: cells for patch, cells in nearby.items() if cells}
        self.capacity = {patch: max(1, len(cells) // ORE_CELLS_PER_REFINERY) for patch, cells in self.ore.items()}
        self.claims = {patch: 0 for patch in self.ore}
        self.defences = 0
        self.crowded: set[tuple[int, int]] = set()
        self.blocked: set[tuple[int, int]] = set()
        self.exits: list[tuple[int, int]] = []
        self.centers: list[tuple[float, float]] = []
        self.reserve(CONSTRUCTION_YARD, self.yard)
        reached = self.reachable(self.blocked)
        self.exits += [approach.cell for approach in self.approaches if approach.cell in reached]
        self.plots = [site for site in (self.refinery_site(ORE_REFINERY) for _ in range(REFINERY_PLOTS)) if site is not None]
        self.rules: dict[Structure, Callable[[Structure], tuple[int, int] | None]] = {
            POWER_PLANT: self.behind_site, RADAR_DOME: self.behind_site, TECH_CENTER: self.behind_site, ORE_REFINERY: self.refinery_plot,
            BARRACKS: self.front_site, WAR_FACTORY: self.front_site, SERVICE_DEPOT: self.front_site, AA_GUN: self.core_site, SAM_SITE: self.core_site,
            PILLBOX: self.approach_site, CAMO_PILLBOX: self.approach_site, TURRET: self.approach_site, FLAME_TOWER: self.approach_site, TESLA_COIL: self.approach_site,
        }
        logger.info(f"Designed base home={self.home} yard={self.yard} front=({self.front[0]:.2f}, {self.front[1]:.2f}) behind=({self.behind[0]:.1f}, {self.behind[1]:.1f}) "
                    f"way_out=({self.way_out[0]:.1f}, {self.way_out[1]:.1f}) approaches={[(approach.cell, len(approach.routes)) for approach in self.approaches]} "
                    f"ore_patches={[(patch.center, self.capacity[patch]) for patch in self.ore]} refinery_plots={self.plots} buildable={len(self.ground)}")

    def site(self, item: Structure) -> tuple[int, int] | None:
        return self.rules.get(item, self.behind_site)(item)

    def behind_site(self, item: Structure) -> tuple[int, int] | None:
        return self.spaced_site(item, self.behind)

    def front_site(self, item: Structure) -> tuple[int, int] | None:
        return self.spaced_site(item, self.way_out)

    def core_site(self, item: Structure) -> tuple[int, int] | None:
        return self.spaced_site(item, self.home)

    def approach_site(self, item: Structure) -> tuple[int, int] | None:
        if not self.approaches:
            logger.debug(f"{item.name}: No site reason=no_approach")
            return None
        approach = self.approaches[self.defences % len(self.approaches)]
        self.defences += 1
        line = self.travel[approach.cell]
        sites = [site for site in self.candidates(item.footprint, self.ground) if self.travel.get(site, math.inf) <= line]
        return self.pick(item, sites, lambda site: distance(self.center(item.footprint, site), approach.cell))

    def refinery_plot(self, item: Refinery) -> tuple[int, int] | None:
        if not self.plots:
            return self.refinery_site(item)
        plot = self.plots.pop(0)
        logger.info(f"Assigned {item.name} plot at={plot} plots_left={len(self.plots)}")
        return plot

    def refinery_site(self, item: Refinery) -> tuple[int, int] | None:
        candidates = self.candidates(item.footprint, self.ground)
        docks = {site: (site[0] + item.dock[0], site[1] + item.dock[1]) for site in candidates}
        for patch in sorted(self.ore, key=lambda patch: self.claims[patch] >= self.capacity[patch]):
            steps = {site: min(max(abs(dock[0] - x), abs(dock[1] - y)) for x, y in self.ore[patch]) for site, dock in docks.items()}
            site = self.pick(item, [site for site in candidates if steps[site] <= ORE_REACH], self.spaced(item.footprint, lambda site: (steps[site], distance(docks[site], self.home))))
            if site is not None:
                self.claims[patch] += 1
                logger.debug(f"{item.name}: Docks at patch={patch.center} steps={steps[site]} claims={self.claims[patch]}/{self.capacity[patch]}")
                return site
        logger.debug(f"{item.name}: No site reason=no_ore_in_reach patches={len(self.ore)}")
        return None

    def spaced_site(self, item: Structure, anchor: tuple[float, float]) -> tuple[int, int] | None:
        footprint = item.footprint
        return self.pick(item, self.candidates(footprint, self.open_ground), self.spaced(footprint, lambda site: distance(self.center(footprint, site), anchor)))

    def spaced(self, footprint: Footprint, score: Callable[[tuple[int, int]], object]) -> Callable[[tuple[int, int]], tuple[int, object]]:
        return lambda site: (-int(min(NUKE_SPACING, self.spacing(footprint, site))), score(site))

    def spacing(self, footprint: Footprint, site: tuple[int, int]) -> float:
        center = self.center(footprint, site)
        return min((distance(center, other) for other in self.centers), default=math.inf)

    def center(self, footprint: Footprint, site: tuple[int, int]) -> tuple[float, float]:
        return site[0] + (footprint.width - 1) / 2, site[1] + (footprint.height - 1) / 2

    def pick(self, item: Structure, sites: list[tuple[int, int]], score: Callable[[tuple[int, int]], object]) -> tuple[int, int] | None:
        for site in sorted(sites, key=score):
            if self.keeps_paths_open(item.footprint, site):
                self.reserve(item, site)
                return site
        logger.debug(f"{item.name}: No site reason=no_room candidates={len(sites)}")
        return None

    def candidates(self, footprint: Footprint, ground: set[tuple[int, int]]) -> list[tuple[int, int]]:
        left, top = self.home[0] - self.radius - footprint.width + 1, self.home[1] - self.radius - footprint.height + 1
        return [(x, y) for y in range(top, self.home[1] + self.radius + 1) for x in range(left, self.home[0] + self.radius + 1)
                if all(cell in ground and cell not in self.crowded for cell in shifted((x, y), footprint.cells))]

    def keeps_paths_open(self, footprint: Footprint, site: tuple[int, int]) -> bool:
        reachable = self.reachable(self.blocked.union(shifted(site, footprint.solid)))
        return all(cell in reachable for cell in self.exits + shifted(site, footprint.open))

    def reachable(self, blocked: set[tuple[int, int]]) -> set[tuple[int, int]]:
        reached = {self.exits[0]}
        frontier = [self.exits[0]]
        while frontier:
            cell = frontier.pop()
            for dx, dy in NEIGHBOURS:
                neighbour = (cell[0] + dx, cell[1] + dy)
                if neighbour in self.region and neighbour not in blocked and neighbour not in reached:
                    reached.add(neighbour)
                    frontier.append(neighbour)
        return reached

    def reserve(self, item: Structure, site: tuple[int, int]):
        footprint = item.footprint
        self.crowded.update((x + dx, y + dy) for x, y in shifted(site, footprint.cells) for dx, dy in CLEARANCE)
        self.blocked.update(shifted(site, footprint.solid))
        self.exits += shifted(site, footprint.open)
        spacing = self.spacing(footprint, site)
        self.centers.append(self.center(footprint, site))
        logger.info(f"Reserved {item.name} at={site} from_home={distance(site, self.home):.1f} spacing={spacing:.1f}")

    def rank(self, routes: list[Route]) -> list[Approach]:
        approaches: list[Approach] = []
        for route in routes:
            cell = self.approach_cell(route)
            joined = next((approach for approach in approaches if distance(approach.cell, cell) <= APPROACH_MERGE), None)
            if joined is None:
                approaches.append(Approach(cell, route))
            else:
                joined.routes.append(route)
        return sorted(approaches, key=lambda approach: -len(approach.routes))

    def approach_cell(self, route: Route) -> tuple[int, int]:
        return route.point_within(min(APPROACH_DISTANCE, route.length() / 2))

    def disc(self, reach: float) -> list[tuple[int, int]]:
        span = math.ceil(reach)
        cells = [(self.home[0] + dx, self.home[1] + dy) for dy in range(-span, span + 1) for dx in range(-span, span + 1) if math.hypot(dx, dy) <= reach]
        return [cell for cell in cells if self.view.inside(cell)]


def shifted(site: tuple[int, int], offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(site[0] + dx, site[1] + dy) for dx, dy in offsets]


def step_cost(dx: int, dy: int) -> int:
    return DIAGONAL_COST if dx and dy else STRAIGHT_COST


def unit(vector: tuple[float, float]) -> tuple[float, float]:
    length = math.hypot(*vector)
    return (vector[0] / length, vector[1] / length) if length else (0.0, 0.0)
