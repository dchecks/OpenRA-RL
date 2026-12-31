import logging

from openra_env.server.openra_environment import OpenRAEnvironment

logger = logging.getLogger(__name__)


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
