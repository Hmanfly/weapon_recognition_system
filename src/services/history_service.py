"""The current player's completed inference records and summary counts."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.management.player import InventoryItem, Player
from src.management.storage import Database
from src.management.weapon import Weapon


class HistoryService:
    def __init__(self, db: Database):
        self.db = db

    def record(
        self, player: Player, audio_path: Path, model: str, result: dict,
        weapon: Weapon | None, item: InventoryItem | None,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """INSERT INTO history(
                    player_id, audio_filename, created_at, model, label, score, score_type,
                    distance, weapon_name, inventory_match, ammo_remaining
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    player.id, audio_path.name, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    str(model), str(result["label"]), result.get("score"), str(result.get("score_type") or "模型分数"),
                    str(result["distance"]) if result.get("distance") is not None else None,
                    weapon.name if weapon else None, item is not None, item.remaining if item else None,
                ),
            )

    def query(self, player: Player, search: str = "", model: str | None = None) -> list[dict]:
        search = search.strip().casefold()
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT audio_filename, created_at, model, label, score, score_type, distance,
                    weapon_name, inventory_match, ammo_remaining FROM history
                WHERE player_id = ? AND (? IS NULL OR model = ?)
                AND (instr(lower(audio_filename), ?) > 0 OR instr(lower(label), ?) > 0
                  OR instr(lower(coalesce(weapon_name, '')), ?) > 0)
                ORDER BY id DESC""", (player.id, model, model, search, search, search),
            )
            return [dict(row) for row in rows]

    def summary(self, player: Player) -> dict:
        rows = self.query(player)
        return {
            "total": len(rows),
            "matched": sum(row["inventory_match"] for row in rows),
            "labels": dict(Counter(row["label"] for row in rows)),
            "models": dict(Counter(row["model"] for row in rows)),
        }
