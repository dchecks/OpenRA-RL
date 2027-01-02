import logging

from openra_env.bots.goal_bot.map_view import MapView, OrePatch
from openra_env.models import OpenRAObservation

logger = logging.getLogger(__name__)

START_TYPES = ("mcv", "fact")


class Intel:
    def __init__(self):
        self.home = (0, 0)
        self.ore_patches: list[OrePatch] = []

    def survey(self, obs: OpenRAObservation):
        starts = [(unit.cell_x, unit.cell_y) for unit in obs.units if unit.type in START_TYPES] + [(building.cell_x, building.cell_y) for building in obs.buildings if building.type in START_TYPES]
        self.home = starts[0]
        self.ore_patches = sorted(MapView(obs).ore_patches(), key=lambda patch: patch.distance_to(self.home))
        nearest = self.ore_patches[0].center if self.ore_patches else None
        logger.info(f"Surveyed home={self.home} ore_patches={len(self.ore_patches)} nearest_patch={nearest}")
