from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.pacer import Pacer
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import CommandModel, OpenRAObservation, UnitInfoModel


class SquadWant(Want):
    def __init__(self, squad: Squad):
        super().__init__(squad.item, squad.size)
        self.squad = squad

    def met(self, obs: OpenRAObservation) -> bool:
        return len(self.squad.members(obs)) >= self.count

    def underway(self, obs: OpenRAObservation) -> bool:
        return len(self.squad.members(obs)) + self.item.queued(obs) >= self.count


class MilitaryGoal(Goal):
    def __init__(self, name: str, squad: Squad, after: Goal | None = None):
        super().__init__(name, after)
        self.squad = squad
        self.want = SquadWant(squad)
        self.pacer = Pacer()

    def squads(self) -> list[Squad]:
        return [self.squad]

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [self.want]

    def order(self, obs: OpenRAObservation, unit: UnitInfoModel, command: CommandModel) -> list[CommandModel]:
        if not self.pacer.ready(unit.actor_id, obs.tick):
            return []
        self.pacer.hold(unit.actor_id, obs.tick)
        return [command]


def cell_of(actor: UnitInfoModel) -> tuple[int, int]:
    return actor.cell_x, actor.cell_y
