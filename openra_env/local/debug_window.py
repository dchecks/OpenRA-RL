import argparse
import logging
import sys
import threading
import time

from openra_env.local.debug_hub import GAME_WATCH_INTERVAL_S, HUB_URL, WINDOW_TITLE, DebugHub, HubServer
from openra_env.local.native_debug_window import NativeDebugWindow

LOG_FORMAT = "%(asctime)s - %(levelname)-5s - %(name)-10.10s - %(message)s - (%(filename)s:%(lineno)s)"

logger = logging.getLogger(__name__)


def run_debug_window(game_pid: int):
    hub = DebugHub(game_pid)
    server = HubServer(hub.create_app())
    server.start()
    logger.info(f"Debug window server running at {HUB_URL} game_pid={game_pid}")
    window = NativeDebugWindow(WINDOW_TITLE, HUB_URL, game_pid)
    window.open()

    def close_when_game_exits():
        while not hub.should_close():
            time.sleep(GAME_WATCH_INTERVAL_S)
        logger.info(f"Game process {hub.game_pid} exited, closing debug window events={len(hub.events)}")
        window.close()

    threading.Thread(target=close_when_game_exits, daemon=True).start()
    window.run()
    logger.info(f"Debug window stopped events={len(hub.events)}")
    server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Native window showing live state and reasoning of the game's bots")
    parser.add_argument("--game-pid", type=int, required=True, help="OpenRA process id; the window closes when it exits")
    arguments = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.DEBUG, format=LOG_FORMAT)
    run_debug_window(arguments.game_pid)
