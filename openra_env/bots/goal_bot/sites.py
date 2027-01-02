from openra_env.bots.goal_bot.items import Structure
from openra_env.bots.goal_bot.layout import BaseDesign


class Sites:
    def __init__(self, design: BaseDesign, item: Structure):
        self.design = design
        self.item = item
        self.reserved: dict[int, tuple[int, int] | None] = {}

    def want_cell(self, count: int) -> tuple[int, int] | None:
        if count not in self.reserved:
            self.reserved[count] = self.design.site(self.item)
        return self.reserved[count]
