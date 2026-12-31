import logging

from openra_env.models import ActionType, CommandModel
from openra_env.server.openra_environment import OpenRAEnvironment

logger = logging.getLogger(__name__)

OPENING_BUILDING = "powr"
CONSTRUCTION_YARD = "fact"
MCV = "mcv"
OPENING_MAX_TICKS = 750


class AttachedOpenRAEnvironment(OpenRAEnvironment):

    def __init__(self, session_id: str):
        super().__init__(bot_type="human")
        self._session_id = session_id

    def _start_game(self) -> bool:
        self._bridge.session_id = self._session_id
        logger.info(f"{self._session_id}: Attaching to lobby game on port {self._config.grpc_port}")
        ready = self._bridge.wait_for_ready(max_retries=60, retry_interval=1.0)
        logger.info(f"{self._session_id}: Attached ready={ready}")
        return ready

    def _stop_game(self):
        logger.debug(f"{self._session_id}: Closing bridge connection, game left running")
        self._bridge.close()

    def _before_planning(self):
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
