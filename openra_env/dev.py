import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from openra_env.cli.commands import cmd_sync_bots, configure_bot_logging, serve_and_play

ENGINE_DIR = Path(__file__).resolve().parents[1] / "OpenRA"
DOTNET = Path.home() / ".dotnet" / "dotnet"
MAP = "mass-confliction.oramap"
DEV_SLOT = "Multi0"
OPPONENT = "Multi1:normal"

logger = logging.getLogger("dev")


def stop_on_terminate(signum: int, frame: object):
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="Start OpenRA straight into a skirmish and run a lobby bot in this process")
    parser.add_argument("bot_type")
    args = parser.parse_args()

    configure_bot_logging()
    cmd_sync_bots(str(ENGINE_DIR))
    command = [str(DOTNET), str(ENGINE_DIR / "bin" / "OpenRA.dll"), f"Engine.EngineDir={ENGINE_DIR}", "Game.Mod=ra",
               f"Launch.Map={MAP}", f"Launch.Bots={DEV_SLOT}:{args.bot_type},{OPPONENT}", f"Launch.DevBot={DEV_SLOT}"]
    logger.info(f"Starting game map={MAP} bot={args.bot_type} slot={DEV_SLOT} opponent={OPPONENT}")
    game = subprocess.Popen(command, cwd=ENGINE_DIR)

    def exit_when_game_closes():
        code = game.wait()
        logger.info(f"Game closed code={code}, exiting")
        os._exit(0)

    threading.Thread(target=exit_when_game_closes, daemon=True).start()
    signal.signal(signal.SIGTERM, stop_on_terminate)
    try:
        serve_and_play(args.bot_type, "")
    finally:
        if game.poll() is None:
            logger.info("Stopping the game")
            game.terminate()


if __name__ == "__main__":
    main()
