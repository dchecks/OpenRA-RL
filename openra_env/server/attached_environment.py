import logging

from openra_env.config import ToolsConfig, load_config
from openra_env.game_data import WATER_BUILDINGS, get_faction_info, get_unit_stats
from openra_env.models import ActionType, CommandModel
from openra_env.naming import describe
from openra_env.server.bridge_client import observation_to_dict
from openra_env.server.openra_environment import OpenRAEnvironment

logger = logging.getLogger(__name__)

OPENING_BUILDING = "powr"
CONSTRUCTION_YARD = "fact"
MCV = "mcv"
OPENING_MAX_TICKS = 750
BRIEFING_RESOURCE_PATCHES = 3


class AttachedOpenRAEnvironment(OpenRAEnvironment):

    def __init__(self, session_id: str):
        super().__init__(config=load_config(opponent={"bot_type": "human"}, tools={"disabled": [*ToolsConfig().disabled, "surrender"]}))
        self._session_id = session_id

    def _start_game(self) -> bool:
        self._bridge.session_id = self._session_id
        logger.info(f"{self._session_id}: Attaching to lobby game on port {self._config.grpc_port}")
        ready = self._bridge.wait_for_ready(max_retries=60, retry_interval=1.0)
        logger.info(f"{self._session_id}: Attached ready={ready}")
        return ready

    def _build_initial_obs_from_state(self, game_state) -> dict:
        obs = observation_to_dict(self._bridge.observe())
        visible = len(obs["visible_enemies"]) + len(obs["visible_enemy_buildings"])
        logger.info(f"{self._session_id}: First look tick={obs['tick']} units={len(obs['units'])} buildings={len(obs['buildings'])} players={len(obs['players'])} visible_enemies={visible}")
        return obs

    def _map_analysis(self) -> dict:
        analysis = super()._map_analysis()
        analysis.pop("enemy_estimated_position", None)
        analysis.pop("base_to_enemy_distance", None)
        for quadrant in analysis.get("quadrant_summary", {}).values():
            if quadrant.get("note") == "enemy base area":
                quadrant["note"] = ""
        analysis["strategic_notes"] = [note for note in analysis.get("strategic_notes", []) if "distance to enemy" not in note.lower()]
        return analysis

    def _planning_extras(self) -> dict:
        briefing = self._briefing()
        logger.info(f"{self._session_id}: Briefing prepared chars={len(briefing)}")
        return {"briefing": briefing}

    def _briefing(self) -> str:
        obs = self._last_obs
        faction_info = get_faction_info(self._player_faction) or {}
        analysis = self._map_analysis()
        players = obs.get("players", [])
        names = {player["internal_name"]: player["name"] for player in players}

        lines = [f"You are playing as {self._player_faction} ({faction_info.get('side', 'unknown')}). {faction_info.get('description', '')}".strip()]
        lines.append(f"Map: {analysis.get('map_name')}, {analysis.get('width')}x{analysis.get('height')} cells, {analysis.get('map_type', 'unknown terrain')}, {'has water' if analysis.get('has_water') else 'no water'}.")
        base = analysis.get("base_position", {})
        starting = ", ".join(f"{describe(item['type'])} at ({item['cell_x']},{item['cell_y']})" for item in obs.get("units", []) + obs.get("buildings", []))
        lines.append(f"Your start: base around cell ({base.get('x')},{base.get('y')}); you have {starting or 'nothing'}.")
        buildings = faction_info.get("available_buildings", [])
        units = faction_info.get("available_units", [])
        if not analysis.get("has_water"):
            buildings = [code for code in buildings if code not in WATER_BUILDINGS]
            units = [code for code in units if (get_unit_stats(code) or {}).get("category") != "ship"]
        lines.append("Buildings you can build: " + ", ".join(describe(code) for code in buildings))
        lines.append("Units you can build: " + ", ".join(describe(code) for code in units))

        lines.append("Players in this game:")
        for player in players:
            team = player["team"] or "none"
            if player["relationship"] == "self":
                lines.append(f"- {player['name']} (you): team {team}, faction {player['faction']}")
            else:
                lines.append(f"- {player['name']}: {player['relationship']}, team {team}, faction {player['faction']}, {'AI' if player['is_bot'] else 'human'}")

        patches = analysis.get("resource_patches", [])[:BRIEFING_RESOURCE_PATCHES]
        if patches:
            ore = [f"({patch['center_x']},{patch['center_y']}) {patch['cells']} cells, {abs(patch['center_x'] - base.get('x', 0)) + abs(patch['center_y'] - base.get('y', 0))} from your base" for patch in patches]
            lines.append("Nearest ore: " + "; ".join(ore))
        lines.append(f"Map explored: {analysis.get('exploration', {}).get('explored_percent', 0)}%.")

        seen: dict[str, list[str]] = {}
        for building in obs.get("visible_enemy_buildings", []):
            seen.setdefault(names.get(building["owner"], building["owner"]), []).append(f"{describe(building['type'])} at ({building['cell_x']},{building['cell_y']})")
        for unit in obs.get("visible_enemies", []):
            seen.setdefault(names.get(unit["owner"], unit["owner"]), []).append(f"{describe(unit['type'])} at ({unit['cell_x']},{unit['cell_y']})")
        if seen:
            lines.append("What you can see of other players right now:")
            lines.extend(f"- {name}: {', '.join(items)}" for name, items in seen.items())
        else:
            lines.append("You cannot see any other player's units or buildings yet.")
        return "\n".join(lines)

    def _stop_game(self):
        logger.debug(f"{self._session_id}: Closing bridge connection, game left running")
        self._bridge.close()

    def _after_planning(self):
        obs = self._execute_commands([])
        mcv = next((unit for unit in self._last_obs.get("units", []) if unit["type"] == MCV), None)
        if mcv is None:
            logger.info(f"{self._session_id}: Opening skipped reason=no_mcv tick={obs.get('tick')}")
            return

        logger.info(f"{self._session_id}: Opening deploying mcv={mcv['actor_id']}")
        self._execute_commands([CommandModel(action=ActionType.DEPLOY, actor_id=mcv["actor_id"])])
        for _ in range(OPENING_MAX_TICKS):
            if any(building["type"] == CONSTRUCTION_YARD for building in self._last_obs.get("buildings", [])):
                break
            self._execute_commands([])
        else:
            logger.info(f"{self._session_id}: Opening stopped reason=no_construction_yard tick={self._last_obs.get('tick')}")
            return

        self._queue_with_auto_placement(OPENING_BUILDING, 0, 0)
        logger.info(f"{self._session_id}: Opening queued {OPENING_BUILDING} tick={self._last_obs.get('tick')}")
