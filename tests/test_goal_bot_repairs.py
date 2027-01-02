from openra_env.bots.goal_bot.goal_bot import GoalBot
from openra_env.bots.goal_bot.pacer import ORDER_LATENCY_TICKS
from openra_env.bots.goal_bot.repairs import Repairs
from openra_env.models import ActionType, BuildingInfoModel, CommandModel, OpenRAObservation


def standing(tick: int, health: float, repairing: bool = False) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, buildings=[BuildingInfoModel(actor_id=40, type="powr", hp_percent=health, is_repairing=repairing), BuildingInfoModel(actor_id=41, type="proc", hp_percent=0.9)])


def test_damaged_buildings_are_repaired_once_each():
    # Requirement: a building below REPAIR_BELOW health that isn't already repairing gets one repair order; the engine's repair is a toggle,
    # so no second order goes out while the first takes effect or once it is repairing, and lightly damaged buildings are left alone.
    bot = GoalBot()
    bot.goals = [Repairs("repairs")]

    assert bot.decide(standing(100, 0.5)).commands == [CommandModel(action=ActionType.REPAIR, actor_id=40)]
    assert bot.decide(standing(100 + ORDER_LATENCY_TICKS - 1, 0.5)).commands == []
    assert bot.decide(standing(200, 0.55, repairing=True)).commands == []
    assert "repairs" in bot.achieved
