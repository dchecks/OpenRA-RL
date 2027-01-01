from openra_env.bots.base import ObservationBot
from openra_env.models import OpenRAAction, OpenRAObservation


class DanBot(ObservationBot):
    lobby_type = "dan-bot"

    @classmethod
    def lobby_name(cls) -> str:
        return "Dan's Bot"

    def decide(self, obs: OpenRAObservation) -> OpenRAAction:
        return OpenRAAction(commands=[])
