from openra_env.bots.goal_bot.goal import Goal, Want
from openra_env.bots.goal_bot.items import Unit
from openra_env.bots.goal_bot.pacer import Pacer
from openra_env.bots.goal_bot.squad import Squad
from openra_env.models import CommandModel, OpenRAObservation, UnitInfoModel


class SquadWant(Want):
    def __init__(self, squad: Squad, item: Unit):
        super().__init__(item, squad.composition[item])
        self.squad = squad

    def met(self, obs: OpenRAObservation) -> bool:
        return self.squad.count(obs, self.item) >= self.count

    def underway(self, obs: OpenRAObservation) -> bool:
        return self.squad.count(obs, self.item) + self.item.queued(obs) >= self.count


class MilitaryGoal(Goal):
    def __init__(self, name: str, squad: Squad, after: Goal | None = None):
        super().__init__(name, after)
        self.squad = squad
        self.pacer = Pacer()

    def observe(self, obs: OpenRAObservation):
        self.squad.observe(obs, self.name)

    def squads(self) -> list[Squad]:
        return [self.squad]

    def wants(self, obs: OpenRAObservation) -> list[Want]:
        return [SquadWant(self.squad, item) for item in self.squad.composition]

    def order(self, obs: OpenRAObservation, unit: UnitInfoModel, command: CommandModel) -> list[CommandModel]:
        if not self.pacer.ready(unit.actor_id, obs.tick):
            return []
        self.pacer.hold(unit.actor_id, obs.tick)
        return [command]


def cell_of(actor: UnitInfoModel) -> tuple[int, int]:
    return actor.cell_x, actor.cell_y
