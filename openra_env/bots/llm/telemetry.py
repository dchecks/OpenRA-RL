import json
import logging
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from openra_env.bots.llm.debug_hub import HUB_URL

logger = logging.getLogger(__name__)

DEBUG_LOG_DIR = Path.home() / ".openra-rl" / "debug-logs"
DEBUG_WINDOW_LOG = "debug-window.log"
DEBUG_WINDOW_MODULE = "openra_env.bots.llm.debug_window"


class DebugTelemetry:

    def __init__(self, session_id: str, bot_name: str):
        self.session_id = session_id
        self.bot_name = bot_name
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M")
        slug = re.sub(r"[^a-z0-9.]+", "-", bot_name.lower()).strip("-")
        DEBUG_LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = DEBUG_LOG_DIR / f"{stamp}-{slug}-{session_id}.jsonl"
        logger.info(f"{session_id}: Debug log {self.log_path}")

    @classmethod
    def hub_running(cls) -> bool:
        try:
            return httpx.get(f"{HUB_URL}/health", timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    @classmethod
    def ensure_hub(cls, game_pid: int):
        if cls.hub_running():
            logger.debug(f"Debug window already running at {HUB_URL}, following game_pid={game_pid}")
            httpx.post(f"{HUB_URL}/watch", json={"game_pid": game_pid}, timeout=1)
            return
        logger.info(f"Starting debug window {DEBUG_WINDOW_MODULE} game_pid={game_pid}")
        DEBUG_LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (DEBUG_LOG_DIR / DEBUG_WINDOW_LOG).open("a", encoding="utf-8") as window_log:
            subprocess.Popen([sys.executable, "-m", DEBUG_WINDOW_MODULE, "--game-pid", str(game_pid)], stdin=subprocess.DEVNULL, stdout=window_log, stderr=subprocess.STDOUT, start_new_session=True)

    def publish(self, entry: dict):
        event = {"session": self.session_id, "bot": self.bot_name, "time": datetime.now(timezone.utc).isoformat(), "entry": entry}
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")
        try:
            httpx.post(f"{HUB_URL}/events", json=event, timeout=1)
        except httpx.HTTPError as error:
            logger.debug(f"{self.session_id}: Debug event not delivered reason={error!r}")

    def status(self, text: str):
        self.publish({"role": "status", "phase": "status", "content": text})


class TelemetryTrace(list):

    def __init__(self, telemetry: DebugTelemetry):
        super().__init__()
        self.telemetry = telemetry

    def append(self, entry: dict):
        super().append(entry)
        self.telemetry.publish(entry)
