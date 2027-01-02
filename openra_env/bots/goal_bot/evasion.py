import logging

from openra_env.bots.goal_bot.map_view import MapView, distance
from openra_env.models import ActionType, AttackModel, CommandModel, OpenRAObservation, UnitInfoModel

logger = logging.getLogger(__name__)

SELF = "self"
EVADE_MIN_TICKS = 15
EVADE_DISTANCE = 3
EVADE_HOLD_TICKS = 40
HOMING_WEAPONS = ("APTusk", "Dragon", "HellfireAA", "HellfireAG", "MammothTusk", "Maverick", "Nike", "RedEye", "Stinger", "StingerAA", "SubMissile", "SubMissileAA", "TorpTube")


class Evasion:
    def __init__(self):
        self.until: dict[int, int] = {}

    def evading(self, actor_id: int) -> bool:
        return actor_id in self.until

    def orders(self, obs: OpenRAObservation, view: MapView) -> list[CommandModel]:
        self.until = {actor_id: tick for actor_id, tick in self.until.items() if tick > obs.tick}
        ours = {player.internal_name for player in obs.players if player.relationship == SELF}
        units = {unit.actor_id: unit for unit in obs.units}
        commands = []
        for shot in obs.attacks:
            unit = units.get(shot.target_id)
            if unit is None or shot.target_owner not in ours or shot.lands_in_ticks < EVADE_MIN_TICKS or shot.weapon in HOMING_WEAPONS or self.evading(unit.actor_id):
                continue
            escape = self.escape(unit, shot, view)
            if escape is None:
                logger.debug(f"{unit.actor_id}: No escape from {shot.weapon} reason=no_passable_cell at={(unit.cell_x, unit.cell_y)}")
                continue
            self.until[unit.actor_id] = obs.tick + EVADE_HOLD_TICKS
            shooter = f"{shot.attacker_type}@{(shot.attacker_cell_x, shot.attacker_cell_y)}" if shot.attacker_visible else "unseen"
            logger.info(f"{unit.actor_id}: Evading {shot.weapon} from={shooter} impact={(shot.impact_cell_x, shot.impact_cell_y)} lands_in={shot.lands_in_ticks} to={escape} tick={obs.tick}")
            commands.append(CommandModel(action=ActionType.MOVE, actor_id=unit.actor_id, target_x=escape[0], target_y=escape[1]))
        return commands

    def escape(self, unit: UnitInfoModel, shot: AttackModel, view: MapView) -> tuple[int, int] | None:
        impact = (shot.impact_cell_x, shot.impact_cell_y)
        shooter = (shot.attacker_cell_x, shot.attacker_cell_y) if shot.attacker_visible else impact
        ring = [(unit.cell_x + dx, unit.cell_y + dy) for dx in range(-EVADE_DISTANCE, EVADE_DISTANCE + 1) for dy in range(-EVADE_DISTANCE, EVADE_DISTANCE + 1) if max(abs(dx), abs(dy)) == EVADE_DISTANCE]
        open_cells = [cell for cell in ring if view.inside(cell) and view.passable(cell)]
        return max(open_cells, key=lambda cell: (round(distance(cell, impact), 1), distance(cell, shooter)), default=None)
