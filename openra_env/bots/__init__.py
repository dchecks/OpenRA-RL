import importlib
import logging
from pathlib import Path

from openra_env.bots.base import LobbyBot

logger = logging.getLogger(__name__)

BOTS_DIR = Path(__file__).parent

for bot_dir in sorted(path for path in BOTS_DIR.iterdir() if path.is_dir() and not path.name.startswith(("_", "."))):
    if (bot_dir / f"{bot_dir.name}.py").is_file():
        importlib.import_module(f"{__name__}.{bot_dir.name}.{bot_dir.name}")
    else:
        logger.debug(f"{bot_dir.name}: skipped reason=no_entry_file expected={bot_dir.name}.py")


def lobby_bot_classes(base: type) -> list[type]:
    found = []
    for subclass in base.__subclasses__():
        found.append(subclass)
        found.extend(lobby_bot_classes(subclass))
    return found


LOBBY_BOTS = {bot_class.lobby_type: bot_class for bot_class in lobby_bot_classes(LobbyBot) if bot_class.lobby_type}


def lobby_rules_yaml() -> str:
    lines = ["Player:"]
    for bot_type, bot_class in sorted(LOBBY_BOTS.items()):
        lines += [
            f"\tExternalBotBridge@{bot_type}:",
            f"\t\tName: bot-lobby-{bot_type}.name",
            f"\t\tType: {bot_type}",
            f"\t\tCategory: {bot_class.lobby_category}",
            "\t\tPort: 9999",
            "\t\tObservationInterval: 9999",
        ]
    return "\n".join(lines) + "\n"


def lobby_fluent() -> str:
    entries = [f"bot-lobby-{bot_type} =\n    .name = {bot_class.lobby_name()}\n" for bot_type, bot_class in sorted(LOBBY_BOTS.items())]
    return "\n".join(entries)
