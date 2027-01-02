import base64
import math
from array import array

from openra_env.bots.goal_bot.intel import Intel
from openra_env.bots.goal_bot.items import BARRACKS, CONSTRUCTION_YARD, ORE_REFINERY, PILLBOX, POWER_PLANT, RADAR_DOME, SERVICE_DEPOT, TECH_CENTER, TURRET, WAR_FACTORY, Footprint, Structure
from openra_env.bots.goal_bot.layout import NUKE_SPACING, ORE_REACH, BaseDesign
from openra_env.bots.goal_bot.map_view import MapView
from openra_env.models import MapInfoModel, OpenRAObservation, SpawnPointModel, UnitInfoModel

CHANNELS = 9
CLEAR = 2
ORE = 4
ROAD = 6
ROCK = 7
ROUGH = 8
SIZE = 64
HOME = (32, 32)
EAST = (60, 32)
PHASE_ONE = [POWER_PLANT, ORE_REFINERY, BARRACKS, WAR_FACTORY, POWER_PLANT, ORE_REFINERY, PILLBOX, PILLBOX, TURRET]
PHASE_TWO = [RADAR_DOME, TECH_CENTER, SERVICE_DEPOT, POWER_PLANT, POWER_PLANT, POWER_PLANT, ORE_REFINERY]
DEFENCES = (PILLBOX, TURRET)


def block(left: int, top: int, right: int, bottom: int) -> list[tuple[int, int]]:
    return [(x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)]


def observation(spawns: tuple[tuple[int, int], ...] = (HOME, EAST), ore: list[tuple[int, int]] = (), rock: list[tuple[int, int]] = (),
                terrain: dict[tuple[int, int], int] | None = None, walled: list[tuple[int, int]] = ()) -> OpenRAObservation:
    values = array("f", [0.0] * (SIZE * SIZE * CHANNELS))
    for y in range(SIZE):
        for x in range(SIZE):
            values[(y * SIZE + x) * CHANNELS] = CLEAR
            values[(y * SIZE + x) * CHANNELS + 3] = 1.0
    for x, y in ore:
        values[(y * SIZE + x) * CHANNELS] = ORE
        values[(y * SIZE + x) * CHANNELS + 2] = 1.0
    for x, y in rock:
        values[(y * SIZE + x) * CHANNELS] = ROCK
        values[(y * SIZE + x) * CHANNELS + 3] = 0.0
    for x, y in walled:
        values[(y * SIZE + x) * CHANNELS + 3] = 0.0
    for (x, y), kind in (terrain or {}).items():
        values[(y * SIZE + x) * CHANNELS] = kind
    return OpenRAObservation(tick=3, units=[UnitInfoModel(actor_id=1, type="mcv", cell_x=HOME[0], cell_y=HOME[1])],
                             map_info=MapInfoModel(width=SIZE, height=SIZE, spawn_points=[SpawnPointModel(cell_x=x, cell_y=y) for x, y in spawns]),
                             spatial_map=base64.b64encode(values.tobytes()).decode("ascii"), spatial_channels=CHANNELS)


def designed(obs: OpenRAObservation) -> BaseDesign:
    intel = Intel()
    intel.survey(obs)
    return BaseDesign(obs, intel)


def placed(site: tuple[int, int], offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(site[0] + dx, site[1] + dy) for dx, dy in offsets]


def center(item: Structure, site: tuple[int, int]) -> tuple[float, float]:
    return site[0] + (item.footprint.width - 1) / 2, site[1] + (item.footprint.height - 1) / 2


def dock(site: tuple[int, int]) -> tuple[int, int]:
    return site[0] + ORE_REFINERY.dock[0], site[1] + ORE_REFINERY.dock[1]


def steps(first: tuple[int, int], second: tuple[int, int]) -> int:
    return max(abs(first[0] - second[0]), abs(first[1] - second[1]))


def reachable(start: tuple[int, int], blocked: set[tuple[int, int]]) -> set[tuple[int, int]]:
    seen = {start}
    frontier = [start]
    while frontier:
        x, y = frontier.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell = (x + dx, y + dy)
                if 0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE and cell not in blocked and cell not in seen:
                    seen.add(cell)
                    frontier.append(cell)
    return seen


def test_footprints_come_from_the_rules():
    # Requirement: a structure's footprint is the rules' Footprint string: '_' is empty, '=' is a passable bib, every other mark blocks.
    refinery = Footprint("_X_ xxx X== ===")

    assert (refinery.width, refinery.height) == (3, 4)
    assert (1, 0) in refinery.solid and (0, 0) not in refinery.cells
    assert refinery.open == [(1, 2), (2, 2), (0, 3), (1, 3), (2, 3)]
    assert ORE_REFINERY.dock in refinery.open


def test_clear_and_road_inside_the_bounds_are_buildable():
    # Requirement: buildings go only on Clear or Road terrain inside the playable bounds (the engine marks cells outside them impassable), never on ore or rough ground.
    view = MapView(observation(ore=[(5, 5)], terrain={(6, 5): ROAD, (7, 5): ROUGH, (8, 5): CLEAR}, walled=[(8, 5)]))

    assert [view.buildable((x, 5)) for x in range(4, 9)] == [True, False, True, False, False]


def test_the_yard_sits_where_the_mcv_deploys():
    # Requirement: the construction yard's top-left is the MCV's cell plus the MCV's deploy offset (-1, -1).
    assert designed(observation()).yard == (31, 31)


def test_sites_stay_in_the_build_radius_on_open_ground_with_a_gap_between_buildings():
    # Requirement: every cell of every site is within the yard's build radius of the MCV's cell, on buildable ground, and buildings keep a cell of space between them.
    design = designed(observation(ore=block(40, 24, 46, 30), rock=block(20, 36, 26, 42)))
    sites = [(CONSTRUCTION_YARD, design.yard)] + [(item, design.site(item)) for item in PHASE_ONE + PHASE_TWO]
    footprints = [placed(site, item.footprint.cells) for item, site in sites]

    assert all(site is not None for _, site in sites)
    assert all(math.dist(cell, HOME) <= CONSTRUCTION_YARD.build_radius and design.view.buildable(cell) for footprint in footprints for cell in footprint)
    assert all(steps(first, second) >= 2 for index, footprint in enumerate(footprints) for other in footprints[index + 1:] for first in footprint for second in other)


def test_refineries_dock_next_to_the_nearest_ore_facing_it():
    # Requirement: the first refinery goes as close to the nearest ore as it can, with its dock (the bottom-middle bib cell) two steps from the ore below it.
    ore = block(28, 40, 36, 44)
    site = designed(observation(ore=ore)).site(ORE_REFINERY)
    nearest = min(ore, key=lambda cell: steps(dock(site), cell))

    assert steps(dock(site), nearest) == 2
    assert nearest[1] > dock(site)[1]


def test_a_second_refinery_goes_to_the_next_patch_when_the_first_is_crowded():
    # Requirement: a small patch feeds one refinery, so the second refinery docks at the next nearest patch.
    near, far = block(40, 30, 42, 33), block(20, 30, 22, 33)
    design = designed(observation(ore=near + far))
    first, second = design.site(ORE_REFINERY), design.site(ORE_REFINERY)

    assert min(steps(dock(first), cell) for cell in near) <= ORE_REACH
    assert min(steps(dock(second), cell) for cell in far) <= ORE_REACH


def test_refineries_share_the_only_patch_in_reach():
    # Requirement: with no other patch in reach, a crowded patch still takes the next refinery rather than leaving it unplaced.
    ore = block(40, 30, 42, 33)
    design = designed(observation(ore=ore))
    first, second = design.site(ORE_REFINERY), design.site(ORE_REFINERY)

    assert first != second
    assert all(min(steps(dock(site), cell) for cell in ore) <= ORE_REACH for site in (first, second))


def test_power_goes_behind_the_yard_and_production_toward_the_enemy():
    # Requirement: power plants are tucked behind the yard, on the far side from the enemy's start, and the barracks and war factory face the way out towards it.
    design = designed(observation())

    assert all(center(POWER_PLANT, design.site(POWER_PLANT))[0] < HOME[0] for _ in range(3))
    assert center(BARRACKS, design.site(BARRACKS))[0] > HOME[0]
    assert center(WAR_FACTORY, design.site(WAR_FACTORY))[0] > HOME[0]


def test_the_service_depot_goes_toward_the_way_out():
    # Requirement: units drive to the service depot for repairs, so like the barracks and war factory it sits toward the way out to the enemy.
    assert center(SERVICE_DEPOT, designed(observation()).site(SERVICE_DEPOT))[0] > HOME[0]


def test_buildings_stand_a_nuke_apart_when_there_is_room():
    # Requirement: with room in the build radius, every building's centre is at least NUKE_SPACING (the Atomic warhead's largest 5-cell spread step) from every other's,
    # so one strike can't take out several; defences are exempt and still cluster on their approach.
    design = designed(observation(ore=block(40, 24, 46, 30) + block(18, 36, 22, 44)))
    sites = [(item, design.site(item)) for item in PHASE_ONE + PHASE_TWO]
    centres = [center(CONSTRUCTION_YARD, design.yard)] + [center(item, site) for item, site in sites if item not in DEFENCES]
    defences = [site for item, site in sites if item in DEFENCES]

    assert all(math.dist(first, second) >= NUKE_SPACING for index, first in enumerate(centres) for second in centres[index + 1:])
    assert min(math.dist(first, second) for index, first in enumerate(defences) for second in defences[index + 1:]) < NUKE_SPACING


def test_a_cramped_base_packs_tighter_rather_than_leaving_buildings_unplaced():
    # Requirement: when the ground runs out at NUKE_SPACING, a building takes the largest spacing that still fits, down to the one-cell clearance, instead of getting no site.
    island = set(block(25, 25, 39, 39))
    design = designed(observation(rock=[cell for cell in block(0, 0, SIZE - 1, SIZE - 1) if cell not in island]))
    sites = [design.site(POWER_PLANT) for _ in range(8)]

    assert None not in sites
    centres = [center(CONSTRUCTION_YARD, design.yard)] + [center(POWER_PLANT, site) for site in sites]
    spacings = [min(math.dist(centre, earlier) for earlier in centres[:index]) for index, centre in enumerate(centres) if index]
    tiers = [min(NUKE_SPACING, int(spacing)) for spacing in spacings]
    assert min(spacings) < NUKE_SPACING
    assert tiers == sorted(tiers, reverse=True)


def test_defences_sit_on_the_approach_between_home_and_the_enemy():
    # Requirement: defences go out on the approach the enemy takes, between home and the enemy's start and inside the build radius.
    design = designed(observation())
    defences = [design.site(item) for item in (PILLBOX, PILLBOX, TURRET)]

    assert all(site[0] - HOME[0] >= 8 and math.dist(site, EAST) < math.dist(HOME, EAST) for site in defences)
    assert all(math.dist(site, HOME) <= CONSTRUCTION_YARD.build_radius for site in defences)


def test_defences_hold_the_gap_the_enemy_must_come_through():
    # Requirement: the approach follows the ground route, so with a wall between the bases the defences guard its gap on our side, not the straight line to the enemy.
    gap = [(42, y) for y in range(40, 43)]
    design = designed(observation(rock=[cell for cell in block(42, 0, 42, SIZE - 1) if cell not in gap]))
    defences = [design.site(item) for item in (PILLBOX, PILLBOX, TURRET)]

    assert all(site[0] < 42 and math.dist(site, (42, 41)) <= 5 for site in defences)
    assert center(POWER_PLANT, design.site(POWER_PLANT))[1] < HOME[1]


def test_buildings_never_shut_the_way_out():
    # Requirement: when the only way out is a corridor three cells wide, no building goes where it would close it, so units and harvesters can still get in and out.
    corridor = block(31, 37, 33, 44)
    walls = [cell for cell in block(24, 22, 40, 44) if not (25 <= cell[0] <= 39 and 23 <= cell[1] <= 36) and cell not in corridor]
    design = designed(observation(rock=walls, spawns=(HOME, (32, 60))))
    sites = [(CONSTRUCTION_YARD, design.yard)] + [(item, site) for item in PHASE_ONE + PHASE_TWO if (site := design.site(item)) is not None]
    blocked = set(walls) | {cell for item, site in sites for cell in placed(site, item.footprint.solid)}
    reached = reachable((32, 50), blocked)

    assert WAR_FACTORY in [item for item, _ in sites]
    assert all(cell in reached for item, site in sites for cell in placed(site, item.footprint.open))


def test_a_refinery_keeps_its_spot_by_the_ore_whatever_is_asked_for_first():
    # Requirement: refinery plots by the ore are staked out when the base is designed, so a power plant asked for first cannot take the refinery's spot.
    ore = block(16, 28, 23, 36)
    alone = designed(observation(ore=ore))
    crowded = designed(observation(ore=ore))
    crowded.site(POWER_PLANT)

    assert crowded.site(ORE_REFINERY) == alone.site(ORE_REFINERY)


def test_phase_two_still_finds_room_and_ore_after_phase_one():
    # Requirement: a later build-out phase (tech center, more power, more refineries) is not boxed in by the first; refinery plots next to the ore are staked out first.
    ore = block(20, 24, 24, 40) + block(44, 38, 48, 42)
    design = designed(observation(ore=ore))
    for item in PHASE_ONE:
        design.site(item)
    later = [(item, design.site(item)) for item in PHASE_TWO]

    assert all(site is not None for _, site in later)
    assert min(steps(dock(later[-1][1]), cell) for cell in ore) <= ORE_REACH


def test_a_map_without_room_leaves_placement_to_the_engine():
    # Requirement: with no map data (or no room left) a site is None, so the building is placed by the engine instead.
    obs = OpenRAObservation(tick=3, units=[UnitInfoModel(actor_id=1, type="mcv", cell_x=40, cell_y=40)])

    assert [designed(obs).site(item) for item in (POWER_PLANT, ORE_REFINERY, PILLBOX)] == [None, None, None]
