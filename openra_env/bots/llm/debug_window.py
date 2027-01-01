import argparse
import logging
import sys

from openra_env.bots.llm.debug_hub import run_debug_window

LOG_FORMAT = "%(asctime)s - %(levelname)-5s - %(name)-10.10s - %(message)s - (%(filename)s:%(lineno)s)"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Native window showing live state and reasoning of the game's LLM bots")
    parser.add_argument("--game-pid", type=int, required=True, help="OpenRA process id; the window closes when it exits")
    arguments = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.DEBUG, format=LOG_FORMAT)
    run_debug_window(arguments.game_pid)
