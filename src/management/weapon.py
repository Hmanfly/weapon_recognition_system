"""Game weapon catalog records from the course workbook and player entries."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Weapon:
    name: str
    category: str = ""
    damage: float | None = None
    fire_rate: float | None = None
    firing_mode: str = ""
    magazine_capacity: int | None = None
    default_magazines: int = 0
    default_loaded: int = 0
    audio_label: str = ""
    id: int | None = None
