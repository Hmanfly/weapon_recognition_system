"""Game inventory operations scoped to the signed-in player."""

from .player import InventoryItem, Player
from .storage import Database
from .weapon_service import from_row, validate_ammo


class InventoryService:
    def __init__(self, db: Database):
        self.db = db

    def list(self, player: Player, category: str | None = None) -> list[InventoryItem]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT weapons.*, inventory.magazines, inventory.loaded
                FROM inventory JOIN weapons ON weapons.id = inventory.weapon_id
                WHERE inventory.player_id = ? AND (? IS NULL OR weapons.category = ?)
                ORDER BY weapons.name_key""", (player.id, category, category),
            )
            return [InventoryItem(from_row(row), row["magazines"], row["loaded"]) for row in rows]

    def holding(self, player: Player, weapon_id: int) -> InventoryItem | None:
        with self.db.connect() as conn:
            row = conn.execute(
                """SELECT weapons.*, inventory.magazines, inventory.loaded
                FROM inventory JOIN weapons ON weapons.id = inventory.weapon_id
                WHERE inventory.player_id = ? AND inventory.weapon_id = ?""",
                (player.id, weapon_id),
            ).fetchone()
            return InventoryItem(from_row(row), row["magazines"], row["loaded"]) if row else None

    def add(self, player: Player, weapon_id: int) -> None:
        with self.db.connect() as conn:
            cursor = conn.execute(
                """INSERT OR IGNORE INTO inventory (player_id, weapon_id, magazines, loaded)
                SELECT ?, id, default_magazines, default_loaded FROM weapons WHERE id = ?""",
                (player.id, weapon_id),
            )
            if not cursor.rowcount:
                raise ValueError("武器不存在，或已在当前库存中。")

    def set_ammo(self, player: Player, weapon_id: int, magazines: int, loaded: int) -> None:
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT magazine_capacity FROM weapons WHERE id = ?", (weapon_id,)).fetchone()
            if row is None:
                raise ValueError("该武器已被删除。")
            validate_ammo(row["magazine_capacity"], magazines, loaded)
            cursor = conn.execute(
                """UPDATE inventory SET magazines = ?, loaded = ?
                WHERE player_id = ? AND weapon_id = ?""", (magazines, loaded, player.id, weapon_id),
            )
            if not cursor.rowcount:
                raise ValueError("当前库存中没有这把武器。")

    def remove(self, player: Player, weapon_id: int) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM inventory WHERE player_id = ? AND weapon_id = ?", (player.id, weapon_id))
