from typing import List, Optional

from openra_env.bots.base import ObservationBot
from openra_env.models import OpenRAAction, OpenRAObservation, CommandModel, ActionType


class DanBot(ObservationBot):
    lobby_type = "dan-bot"

    @classmethod
    def lobby_name(cls) -> str:
        return "Dan Bot"

    # ── Deploy MCV ─────────────────────────────────────────────────
    def _handle_deploy(self, obs: OpenRAObservation) -> Optional[CommandModel]:
        mcv = next((u for u in obs.units if u.type == "mcv"), None)

        if mcv and not mcv.is_building:
            return CommandModel(action=ActionType.DEPLOY, actor_id=mcv.actor_id)
        return None

    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        commands: List[CommandModel] = []

        # Priority 1: Deploy MCV
        if obs.tick < 200:
            cmd = self._handle_deploy(obs)
            if cmd:
                commands.append(cmd)

        if not commands:
            commands.append(CommandModel(action=ActionType.NO_OP))
        return OpenRAAction(commands=commands)
