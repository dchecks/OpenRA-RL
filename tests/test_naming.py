"""Tests for the LLM naming layer: the model reads English names with the ID in brackets and may answer with either."""

from openra_env.bots.llm.naming import code_from_llm, describe, for_llm
from openra_env.server.bridge_client import observation_to_dict
from openra_env.generated import rl_bridge_pb2


def test_codes_reach_the_llm_as_english_names_with_the_id():
    # Requirement: every unit or building code the LLM reads is shown as "English Name (id)", including fakes and queue entries.
    shown = for_llm({"available_production": ["syrd", "syrf", "fact"], "production": ["tent@40%"], "units": {"e1": {"cost": 100}}, "faction": "france"})

    assert shown["available_production"] == ["Naval Yard (syrd)", "Fake Naval Yard (syrf)", "Construction Yard (fact)"]
    assert shown["production"] == ["Allied Barracks (tent)@40%"]
    assert shown["units"] == {"Rifle Infantry (e1)": {"cost": 100}}
    assert shown["faction"] == "france"


def test_llm_may_answer_with_the_english_name_or_the_id():
    # Requirement: tool arguments from the LLM are translated back to ids whether it writes the name, the bracketed form or the id.
    assert code_from_llm("Ore Refinery") == "proc"
    assert code_from_llm("ore refinery") == "proc"
    assert code_from_llm("Fake Naval Yard (syrf)") == "syrf"
    assert code_from_llm("proc") == "proc"
    assert describe("unknown") == "unknown"


def test_water_buildings_are_not_offered_on_a_map_without_water():
    # Requirement: naval buildings (and their fakes) are never offered to the bot on a land map, so it cannot queue one it can never place.
    land = rl_bridge_pb2.GameObservation(available_production=["syrd", "syrf", "proc"])
    wet = rl_bridge_pb2.GameObservation(available_production=["syrd", "syrf", "proc"])
    wet.map_info.water_cells = 500

    assert observation_to_dict(land)["available_production"] == ["proc"]
    assert observation_to_dict(wet)["available_production"] == ["syrd", "syrf", "proc"]
