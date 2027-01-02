ORDER_LATENCY_TICKS = 25
TICKS_PER_MINUTE = 1500


class Pacer:
    def __init__(self):
        self.holds: dict[str | int, int] = {}

    def ready(self, key: str | int, tick: int) -> bool:
        return tick >= self.holds.get(key, 0)

    def hold(self, key: str | int, tick: int):
        self.holds[key] = tick + ORDER_LATENCY_TICKS
