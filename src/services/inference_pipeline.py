"""Connect course audio inference to the signed-in player's inventory and history."""

from dataclasses import dataclass
from pathlib import Path

from src.management.player import InventoryItem, Player
from src.management.weapon import Weapon


@dataclass(frozen=True)
class InferenceOutcome:
    result: dict
    weapon: Weapon | None
    held: InventoryItem | None


class InferencePipeline:
    def __init__(self, prediction, weapons, inventory, history):
        self.prediction = prediction
        self.weapons = weapons
        self.inventory = inventory
        self.history = history

    def infer(self, player: Player, path: Path, model: str, top_k: int = 5) -> InferenceOutcome:
        result = self.prediction.predict(path, model, top_k=top_k)
        weapon = self.weapons.match(str(result["label"]))
        held = self.inventory.holding(player, weapon.id) if weapon else None
        self.history.record(player, path, model, result, weapon, held)
        return InferenceOutcome(result, weapon, held)
