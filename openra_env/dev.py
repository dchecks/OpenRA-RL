import argparse
import logging
import os
import subprocess
import threading
from pathlib import Path

from openra_env.cli.commands import cmd_sync_bots, configure_bot_logging, serve_and_play

ENGINE_DIR = Path(__file__).resolve().parents[1] / "OpenRA"
DOTNET = Path.home() / ".dotnet" / "dotnet"
MAP = "mass-confliction.oramap"
DEV_SLOT = "Multi0"
OPPONENT = "Multi1:normal"
GAME_WATCHDOG = 'read line; kill -TERM "$0" 2>/dev/null; sleep 3; kill -KILL "$0" 2>/dev/null'

logger = logging.getLogger("dev")


def start_game(bot_type: str) -> subprocess.Popen:
    command = [str(DOTNET), str(ENGINE_DIR / "bin" / "OpenRA.dll"), f"Engine.EngineDir={ENGINE_DIR}", "Game.Mod=ra",
               f"Launch.Map={MAP}", f"Launch.Bots={DEV_SLOT}:{bot_type},{OPPONENT}", f"Launch.DevBot={DEV_SLOT}"]
    logger.info(f"Starting game map={MAP} bot={bot_type} slot={DEV_SLOT} opponent={OPPONENT}")
    return subprocess.Popen(command, cwd=ENGINE_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def watch_game(game: subprocess.Popen) -> subprocess.Popen:
    watchdog = subprocess.Popen(["/bin/sh", "-c", GAME_WATCHDOG, str(game.pid)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    logger.info(f"Game pid={game.pid} closes when this run ends watchdog={watchdog.pid}")

    def exit_when_game_closes():
        code = game.wait()
        logger.info(f"Game closed code={code}, exiting")
        os._exit(0)

    threading.Thread(target=exit_when_game_closes, daemon=True).start()
    return watchdog


def main():
    parser = argparse.ArgumentParser(description="Start OpenRA straight into a skirmish and run a lobby bot in this process")
    parser.add_argument("bot_type")
    args = parser.parse_args()

    configure_bot_logging()
    cmd_sync_bots(str(ENGINE_DIR))
    game = start_game(args.bot_type)
    watchdog = watch_game(game)
    serve_and_play(args.bot_type, "")
    logger.info(f"Bot finished; the run ends when the game closes watchdog={watchdog.pid}")
    game.wait()


if __name__ == "__main__":
    main()
