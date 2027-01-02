from openra_env.bots.goal_bot.intel import HIT_MEMORY_TICKS, Intel
from openra_env.models import BuildingInfoModel, OpenRAObservation

POWER = BuildingInfoModel(actor_id=40, type="powr", cell_x=12, cell_y=12, hp_percent=1.0)


def standing(tick: int, health: float) -> OpenRAObservation:
    return OpenRAObservation(tick=tick, buildings=[POWER.model_copy(update={"hp_percent": health})])


def test_intel_notices_buildings_losing_health_even_without_seeing_the_attacker():
    # Requirement: the game doesn't tell bots they're under attack, so intel notices any of our buildings losing health (artillery from the fog included)
    # and remembers the hit for HIT_MEMORY_TICKS; repairs don't count as hits.
    intel = Intel()
    intel.update(standing(100, 1.0))
    intel.update(standing(120, 0.8))

    assert [building.actor_id for building in intel.attacked_buildings(standing(120, 0.8))] == [40]
    intel.update(standing(120 + HIT_MEMORY_TICKS, 0.9))
    assert intel.attacked_buildings(standing(120 + HIT_MEMORY_TICKS, 0.9)) == []
