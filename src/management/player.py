"""Player identities and their game inventory."""

from dataclasses import dataclass

from .weapon import Weapon


@dataclass(frozen=True)
class Player:
    id: int
    username: str


@dataclass(frozen=True)
class InventoryItem:
    weapon: Weapon
    magazines: int
    loaded: int

    @property
    def remaining(self) -> int:
        return self.magazines * (self.weapon.magazine_capacity or 0) + self.loaded
