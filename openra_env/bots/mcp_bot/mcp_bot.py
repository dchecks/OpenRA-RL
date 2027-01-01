import logging
import re
from typing import Any

from openra_env.bots.base import LobbyBot
from openra_env.bots.mcp_bot.mcp_ws_client import OpenRAMCPClient

logger = logging.getLogger(__name__)

DAMAGED_ALERT = re.compile(r"DAMAGED: \S+ id=(\d+) at (\d+)% HP")


class MCPBot(LobbyBot):
    """State-machine bot that plays Red Alert using MCP tool calls.

    Phases:
        startup     - Look up tech tree and faction info
        deploy_mcv  - Find and deploy MCV
        build_base  - Build power/barracks/refinery/war factory
        train_army  - Train infantry + vehicles, set rally points
        attack      - Attack-move toward enemy
        sustain     - Repair, sell damaged, power management
    """

    lobby_type = "mcp-bot"
    lobby_category = "Custom"

    @classmethod
    def lobby_name(cls) -> str:
        return "MCP Tool Bot"

    BARRACKS_TYPES = {"tent", "barr"}
    WAR_FACTORY_TYPES = {"weap"}
    BUILD_ORDER = ["powr", "barracks", "proc", "weap", "powr"]
    INFANTRY_TARGET = 6
    GUARD_COUNT = 2
    COMBAT_TYPES = {"e1", "e2", "e3", "e4", "1tnk", "2tnk", "3tnk", "arty", "jeep", "apc"}
    INFANTRY_TYPES = {"e1", "e2", "e3", "e4"}
    VEHICLE_TYPES = {"apc", "1tnk"}
    BUILDING_TYPES = {"powr", "proc", "weap"} | BARRACKS_TYPES
    MAX_TURNS = 3000

    def __init__(self):
        self.env = None
        self.session_id = ""
        self.phase = "startup"
        self.build_index = 0
        self.placement_count = 0
        self.deploy_issued = False
        self._guards_assigned: set[int] = set()
        self._stances_set: set[int] = set()
        self._rally_set: set[int] = set()
        self._repair_issued: set[int] = set()
        self._sold: set[int] = set()
        self._powered_down: set[int] = set()
        self._primary_set: set[int] = set()
        self._apc_trained = False
        self._tools_exercised: set[str] = set()
        self._planning_strategy = ""

    async def play(self, server_url: str, session_id: str):
        self.session_id = session_id
        logger.info(f"{session_id}: MCPBot connecting to {server_url}")
        async with OpenRAMCPClient(base_url=server_url, message_timeout_s=300.0) as env:
            self.env = env
            await env.reset()
            tools = await env.list_tools()
            logger.info(f"{session_id}: Discovered {len(tools)} MCP tools")
            result = await self.run(self.MAX_TURNS)
        final = result["final_state"]
        military = final.get("military", {})
        logger.info(f"{session_id}: Game finished turns={result['turns']} result={final.get('result', '')!r} tick={final.get('tick')} kills={military.get('units_killed', 0)} "
                    f"losses={military.get('units_lost', 0)} planning={bool(result['planning_strategy'])} tools_exercised={result['tools_count']}/{len(tools)}")

    async def call(self, tool_name: str, **kwargs: Any) -> Any:
        """Call an MCP tool and track which tools have been exercised."""
        self._tools_exercised.add(tool_name)
        result = await self.env.call_tool(tool_name, **kwargs)
        return result

    def _log(self, msg: str):
        logger.info(f"{self.session_id}: {msg}")

    # ── Main loop ─────────────────────────────────────────────────

    async def run(self, max_turns: int) -> dict:
        """Run the bot for up to max_turns."""
        # Phase: startup — exercise knowledge tools
        await self._startup()

        turn = 0
        while turn < max_turns:
            state = await self.call("get_game_state")
            if state.get("done"):
                self._log(f"Game over: {state.get('result', '?')}")
                break

            turn += 1
            await self._tick(state, turn)

            if turn % 100 == 0:
                self._print_status(turn, state)

        # End-of-game report
        final_state = await self.call("get_game_state")
        replay = await self.call("get_replay_path")
        self._log(f"Replay: {replay}")

        return {
            "turns": turn,
            "final_state": final_state,
            "replay": replay,
            "tools_exercised": sorted(self._tools_exercised),
            "tools_count": len(self._tools_exercised),
            "planning_strategy": self._planning_strategy,
        }

    # ── Startup: knowledge tools ──────────────────────────────────

    async def _startup(self):
        """Run planning phase and look up game knowledge at game start."""
        self._log("=== Startup: Planning Phase ===")

        # Try the planning phase
        planning = await self.call("start_planning_phase")
        if planning.get("planning_active"):
            self._log(f"Planning active — opponent: {planning.get('opponent_summary', '')[:120]}")

            # Use bulk tools for efficient research
            briefing = await self.call("get_faction_briefing")
            self._log(f"Faction briefing: {briefing.get('side', '?')}, "
                      f"{len(briefing.get('units', {}))} units, "
                      f"{len(briefing.get('buildings', {}))} buildings")

            map_analysis = await self.call("get_map_analysis")
            self._log(f"Map analysis: {map_analysis.get('map_type', '?')}, "
                      f"{len(map_analysis.get('resource_patches', []))} resource patches")

            intel = await self.call("get_opponent_intel")
            aggressiveness = intel.get("aggressiveness", "unknown")
            self._log(f"Opponent aggressiveness: {aggressiveness}")

            # Formulate strategy based on opponent profile
            if aggressiveness in ("high", "very_high"):
                strategy = (
                    "Defensive opening: power plant, barracks, turrets at base entrance, "
                    "then ore refinery for economy. Build war factory for tanks once stable. "
                    "Scout early to find and deny enemy expansion."
                )
            else:
                strategy = (
                    "Rush opening: power plant, barracks, infantry rush while building "
                    "ore refinery. Transition to tanks from war factory."
                )

            result = await self.call("end_planning_phase", strategy=strategy)
            self._planning_strategy = strategy
            self._log(f"Planning complete: {result.get('planning_duration_seconds', '?')}s, strategy: {strategy[:80]}")
        else:
            # Planning disabled server-side
            self._log(f"Planning: {planning.get('message', 'disabled')}")
            briefing = await self.call("get_faction_briefing")
            self._log(f"Faction briefing: {briefing.get('side', '?')}, "
                      f"{len(briefing.get('units', {}))} units, "
                      f"{len(briefing.get('buildings', {}))} buildings")

        map_info = await self.call("get_map_info")
        self._log(f"Map: {map_info.get('map_name', '?')} ({map_info.get('width')}x{map_info.get('height')})")

        self.phase = "deploy_mcv"
        self._log("Phase → deploy_mcv")

    # ── Per-tick decision ─────────────────────────────────────────

    async def _tick(self, state: dict, turn: int):
        self._update_phase(state)

        if self.phase == "deploy_mcv":
            await self._do_deploy(state)
        elif self.phase == "build_base":
            await self._do_build()
        elif self.phase == "train_army":
            await self._do_build()
            await self._do_train()
        elif self.phase == "attack":
            await self._do_build()
            await self._do_train()
            await self._do_combat()
            await self._do_sustain()

        await self.call("advance", ticks=1)

    def _update_phase(self, state: dict):
        has_cy = any(building["type"] == "fact" for building in state["buildings_summary"])
        combat_units = [unit for unit in state["units_summary"] if unit["type"] in self.COMBAT_TYPES]
        non_guard = [unit for unit in combat_units if unit["id"] not in self._guards_assigned]

        if self.phase == "deploy_mcv" and has_cy:
            self.phase = "build_base"
            self._log("Phase → build_base")
        elif self.phase == "build_base" and self.build_index >= len(self.BUILD_ORDER):
            self.phase = "train_army"
            self._log("Phase → train_army")
        elif self.phase == "train_army" and len(non_guard) >= self.INFANTRY_TARGET:
            self.phase = "attack"
            self._log(f"Phase → attack ({len(non_guard)} combat units)")

    # ── Deploy MCV ────────────────────────────────────────────────

    async def _do_deploy(self, state: dict):
        if self.deploy_issued:
            return

        mcv = next((unit for unit in state["units_summary"] if unit["type"] == "mcv"), None)
        if mcv:
            self._log(f"Deploying MCV (actor {mcv['id']})")
            await self.call("deploy_unit", unit_id=mcv["id"])
            self.deploy_issued = True

    # ── Build base ────────────────────────────────────────────────

    def _production_queue(self, state: dict) -> list[dict]:
        queue = []
        for entry in state["production_items"]:
            item, progress = entry.split("@", 1)
            queue.append({"item": item, "progress": int(progress.split("%", 1)[0]) / 100})
        return queue

    async def _do_build(self):
        state = await self.call("get_game_state")
        queue = self._production_queue(state)
        buildings = state["buildings_summary"]
        available = state["available_production"]

        for entry in queue:
            if entry["item"] in self.BUILDING_TYPES and entry["progress"] >= 0.99:
                cy = next((building for building in buildings if building["type"] == "fact"), None)
                if cy:
                    cell_x, cell_y = self._placement_offset(cy)
                    self._log(f"Placing {entry['item']} at ({cell_x}, {cell_y})")
                    await self.call("place_building", building_type=entry["item"], cell_x=cell_x, cell_y=cell_y)
                    self.placement_count += 1

        if self.build_index >= len(self.BUILD_ORDER):
            return

        if any(entry["item"] in self.BUILDING_TYPES for entry in queue):
            return

        item = self.BUILD_ORDER[self.build_index]
        if item == "barracks":
            if "tent" in available:
                item = "tent"
            elif "barr" in available:
                item = "barr"
            else:
                return

        already = sum(1 for building in buildings if building["type"] == item)
        if already > 0 and self.build_index < len(self.BUILD_ORDER) - 1:
            count_in_order = sum(1 for planned in self.BUILD_ORDER[:self.build_index + 1] if planned == item or (planned == "barracks" and item in self.BARRACKS_TYPES))
            if already >= count_in_order:
                self.build_index += 1
                return

        if item in available:
            building_stats = await self.call("lookup_building", building_type=item)
            cost = building_stats.get("cost", 0)
            if state["economy"]["cash"] >= cost:
                self._log(f"Building {item} (#{self.build_index + 1}/{len(self.BUILD_ORDER)}, cost=${cost})")
                await self.call("build_structure", building_type=item)
                self.build_index += 1

        await self._do_rally_points(buildings)

    async def _do_rally_points(self, buildings: list[dict]):
        cy = next((building for building in buildings if building["type"] == "fact"), None)
        if not cy:
            return

        for building in buildings:
            if building["type"] in ("tent", "barr", "weap") and building["id"] not in self._rally_set:
                self._log(f"Setting rally on {building['type']} (actor {building['id']}) → ({cy['cell_x']}, {cy['cell_y']})")
                await self.call("set_rally_point", building_id=building["id"], cell_x=cy["cell_x"], cell_y=cy["cell_y"])
                self._rally_set.add(building["id"])

    def _placement_offset(self, cy: dict) -> tuple[int, int]:
        """Calculate placement position relative to CY."""
        cx = cy.get("pos_x", 0) // 1024 if cy.get("cell_x", 0) == 0 else cy["cell_x"]
        cy_y = cy.get("pos_y", 0) // 1024 if cy.get("cell_y", 0) == 0 else cy["cell_y"]
        offsets = [
            (3, 0), (-3, 0), (0, 3), (0, -3),
            (3, 3), (-3, 3), (3, -3), (-3, -3),
            (6, 0), (-6, 0), (0, 6), (0, -6),
        ]
        idx = self.placement_count % len(offsets)
        dx, dy = offsets[idx]
        return cx + dx, cy_y + dy

    # ── Train army ────────────────────────────────────────────────

    async def _do_train(self):
        state = await self.call("get_game_state")
        queue = self._production_queue(state)
        buildings = state["buildings_summary"]
        units = state["units_summary"]
        available = state["available_production"]
        cash = state["economy"]["cash"]

        has_barracks = any(building["type"] in self.BARRACKS_TYPES for building in buildings)
        infantry_training = any(entry["item"] in self.INFANTRY_TYPES and entry["progress"] < 0.99 for entry in queue)
        infantry = [unit for unit in units if unit["type"] in self.INFANTRY_TYPES]
        total_target = self.INFANTRY_TARGET + self.GUARD_COUNT

        if has_barracks and not infantry_training and len(infantry) < total_target:
            if "e1" in available and cash >= 100:
                self._log(f"Training e1 ({len(infantry)}/{total_target})")
                await self.call("build_unit", unit_type="e1")

        has_weap = any(building["type"] == "weap" for building in buildings)
        vehicle_training = any(entry["item"] in self.VEHICLE_TYPES and entry["progress"] < 0.99 for entry in queue)
        if has_weap and not vehicle_training and not self._apc_trained:
            if "apc" in available and cash >= 800:
                self._log("Training APC")
                await self.call("build_unit", unit_type="apc")
                self._apc_trained = True

        if self.phase == "attack" and has_weap and not vehicle_training:
            if "1tnk" in available and cash >= 700:
                self._log("Training 1tnk (continuous)")
                await self.call("build_unit", unit_type="1tnk")

        for unit in units:
            if unit["id"] in self._stances_set:
                continue
            if unit["type"] not in self.COMBAT_TYPES:
                continue
            stance = "defend" if unit["id"] in self._guards_assigned else "attack_anything"
            await self.call("set_stance", unit_ids=str(unit["id"]), stance=stance)
            self._stances_set.add(unit["id"])

        if len(self._guards_assigned) < self.GUARD_COUNT:
            cy = next((building for building in buildings if building["type"] == "fact"), None)
            if cy:
                for unit in units:
                    if len(self._guards_assigned) >= self.GUARD_COUNT:
                        break
                    if unit["type"] in self.INFANTRY_TYPES and unit["idle"] and unit["id"] not in self._guards_assigned:
                        self._log(f"Assigning {unit['type']} (actor {unit['id']}) to guard CY")
                        await self.call("guard_target", unit_ids=str(unit["id"]), target_actor_id=cy["id"])
                        self._guards_assigned.add(unit["id"])

        for type_set in [self.BARRACKS_TYPES, self.WAR_FACTORY_TYPES]:
            of_type = [building for building in buildings if building["type"] in type_set]
            if len(of_type) >= 2:
                newest = max(of_type, key=lambda building: building["id"])
                if newest["id"] not in self._primary_set:
                    self._log(f"Setting primary: {newest['type']} (actor {newest['id']})")
                    await self.call("set_primary", building_id=newest["id"])
                    self._primary_set.add(newest["id"])

    # ── Combat ────────────────────────────────────────────────────

    async def _do_combat(self):
        state = await self.call("get_game_state")
        enemy_units = state["enemy_summary"]

        idle_fighters = [unit for unit in state["units_summary"] if unit["type"] in self.COMBAT_TYPES and unit["idle"] and unit["id"] not in self._guards_assigned]

        if len(idle_fighters) < 2:
            return

        target_x, target_y = self._find_attack_target(enemy_units, state["enemy_buildings_summary"])

        unit_ids = ",".join(str(unit["id"]) for unit in idle_fighters)
        self._log(f"Attacking with {len(idle_fighters)} units toward ({target_x}, {target_y})")
        await self.call("attack_move", unit_ids=unit_ids, target_x=target_x, target_y=target_y)

        if enemy_units:
            nearby = [unit for unit in idle_fighters[:3] if unit["can_attack"]]
            if nearby:
                await self.call("attack_target", unit_ids=",".join(str(unit["id"]) for unit in nearby), target_actor_id=enemy_units[0]["id"])

    def _find_attack_target(self, enemy_units: list[dict], enemy_buildings: list[dict]) -> tuple[int, int]:
        if enemy_buildings:
            return enemy_buildings[0]["cell_x"], enemy_buildings[0]["cell_y"]
        if enemy_units:
            return enemy_units[0]["cell_x"], enemy_units[0]["cell_y"]
        return 64, 64

    # ── Sustain ───────────────────────────────────────────────────

    async def _do_sustain(self):
        state = await self.call("get_game_state")
        buildings = state["buildings_summary"]
        units = state["units_summary"]
        cash = state["economy"]["cash"]
        damaged = {int(match.group(1)): int(match.group(2)) / 100 for match in map(DAMAGED_ALERT.match, state["alerts"]) if match}

        for building in buildings:
            hp_percent = damaged.get(building["id"], 1.0)
            if hp_percent < 0.7 and building["id"] not in self._repair_issued and cash >= 500:
                self._log(f"Repairing {building['type']} (actor {building['id']}, hp={hp_percent:.0%})")
                await self.call("repair_building", building_id=building["id"])
                self._repair_issued.add(building["id"])

            if hp_percent < 0.2 and building["type"] != "fact" and building["id"] not in self._sold:
                self._log(f"Selling {building['type']} (actor {building['id']}, hp={hp_percent:.0%})")
                await self.call("sell_building", building_id=building["id"])
                self._sold.add(building["id"])

        power_balance = state["power_balance"]
        if power_balance < 0:
            power_down_priority = ["dome", "spen", "syrd", "hpad", "afld", "fix"]
            for building_type in power_down_priority:
                for building in buildings:
                    if building["type"] == building_type and building["id"] not in self._powered_down:
                        self._log(f"Powering down {building['type']} (actor {building['id']}) — power: {power_balance}")
                        await self.call("power_down", building_id=building["id"])
                        self._powered_down.add(building["id"])
                        return

        for unit in units:
            if unit["type"] == "harv" and unit["idle"]:
                self._log(f"Sending harvester {unit['id']} to harvest")
                await self.call("harvest", unit_id=unit["id"])
                break

        fleeing = [unit for unit in units if unit["type"] in self.COMBAT_TYPES and unit["activity"] == "Flee"]
        if fleeing:
            await self.call("stop_units", unit_ids=",".join(str(unit["id"]) for unit in fleeing[:3]))

        idle_scouts = [unit for unit in units if unit["type"] in ("jeep", "e1") and unit["idle"] and unit["id"] not in self._guards_assigned]
        if idle_scouts and len(idle_scouts) > 3:
            await self.call("move_units", unit_ids=str(idle_scouts[0]["id"]), target_x=64, target_y=64)

    # ── Status display ────────────────────────────────────────────

    def _print_status(self, turn: int, state: dict):
        eco = state.get("economy", {})
        power = eco.get("power_provided", 0) - eco.get("power_drained", 0)
        self._log(
            f"Turn {turn:4d} | Tick {state.get('tick', 0):5d} | "
            f"${eco.get('cash', 0):5d} | Pwr:{power:+d} | "
            f"Units:{state.get('own_units', 0)} | "
            f"Enemy:{state.get('visible_enemy_units', 0)} | "
            f"Bldgs:{state.get('own_buildings', 0)} | {self.phase}"
        )
