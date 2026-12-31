"""Catalog queries, validation and the one-time course workbook import."""

from dataclasses import replace
from math import isfinite
from pathlib import Path
import re
import sqlite3
import unicodedata
from zipfile import BadZipFile

from .storage import Database
from .weapon import Weapon


COURSE_ALIASES = {
    "M249": "m249", "M416": "m4", "M16A4": "m16", "AUG": "aug",
    "AKM": "ak", "98K": "kar",
}
FIELDS = (
    "name", "name_key", "category", "damage", "fire_rate", "firing_mode",
    "magazine_capacity", "default_magazines", "default_loaded", "audio_label",
)
SORT_COLUMNS = {"name": "name_key", "damage": "damage", "fire_rate": "fire_rate"}
SORT_DIRECTIONS = {"asc": "ASC", "desc": "DESC"}
CATEGORY_HEADER = "游戏类别"
RATE_HEADER = "射速（发/分钟）"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().casefold()


def ammo_count(value, title: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 1_000_000:
        raise ValueError(f"{title}必须是 0–1000000 的整数。")
    return value


def validate_ammo(capacity: int | None, magazines: int, loaded: int) -> None:
    ammo_count(magazines, "备用弹匣数")
    ammo_count(loaded, "枪内弹量")
    if capacity is None and magazines:
        raise ValueError("请先填写弹匣容量，再记录备用弹匣数。")
    if capacity is not None and loaded > capacity:
        raise ValueError("枪内弹量不能超过弹匣容量。")


def _optional_number(value, title: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError(f"{title}必须是非负数字。")
    return float(value)


def values(weapon: Weapon) -> tuple:
    name = weapon.name.strip()
    category = weapon.category.strip()
    mode = weapon.firing_mode.strip()
    if not name or len(name) > 80:
        raise ValueError("武器名称长度应为 1–80 个字符。")
    if len(category) > 80 or len(mode) > 80:
        raise ValueError("类别与开火模式各不超过 80 个字符。")
    label = normalize(weapon.audio_label)
    if label and not re.fullmatch(r"[a-z0-9-]{1,32}", label):
        raise ValueError("音频标签可使用 1–32 位英文字母、数字和连字符。")
    if label == "nogun":
        raise ValueError("nogun 是课程音频的无枪声标签。")
    capacity = weapon.magazine_capacity
    if capacity is not None:
        ammo_count(capacity, "弹匣容量")
    validate_ammo(capacity, weapon.default_magazines, weapon.default_loaded)
    return (
        name, normalize(name), category, _optional_number(weapon.damage, "伤害"),
        _optional_number(weapon.fire_rate, "射速"), mode, capacity,
        weapon.default_magazines, weapon.default_loaded, label,
    )


def from_row(row: sqlite3.Row) -> Weapon:
    return Weapon(
        id=row["id"], name=row["name"], category=row["category"],
        damage=row["damage"], fire_rate=row["fire_rate"], firing_mode=row["firing_mode"],
        magazine_capacity=row["magazine_capacity"], default_magazines=row["default_magazines"],
        default_loaded=row["default_loaded"], audio_label=row["audio_label"],
    )


class WeaponService:
    def __init__(self, db: Database):
        self.db = db

    def seed(self, workbook_path: Path) -> int:
        """Return how many new records were imported. A reopened app keeps edits."""
        with self.db.connect() as conn:
            if conn.execute("SELECT 1 FROM metadata WHERE key = 'arms_category_rate'").fetchone():
                return 0
            if not workbook_path.is_file() and conn.execute(
                "SELECT 1 FROM metadata WHERE key = 'arms_workbook'"
            ).fetchone():
                return 0
        from openpyxl import load_workbook
        from openpyxl.utils.exceptions import InvalidFileException

        try:
            workbook = load_workbook(workbook_path, read_only=True, data_only=True)
        except (BadZipFile, InvalidFileException) as exc:
            raise ValueError("Arms.xlsx 无法读取，请检查课程武器表是否完整。") from exc
        try:
            rows = iter(workbook.active.values)
            headers = next(rows, ())
            extended = CATEGORY_HEADER in headers and RATE_HEADER in headers
            required = [
                "Name", "Damage", "FiringMode", "弹夹容量", "弹夹数量", "枪内剩余子弹数量",
            ]
            missing = [name for name in required if name not in headers]
            if missing:
                raise ValueError("Arms.xlsx 缺少字段 " + "、".join(missing))
            records = []
            for row in rows:
                fields = dict(zip(headers, row))
                if fields["Name"] is None:
                    continue
                name = str(fields["Name"]).strip()
                records.append(values(Weapon(
                    name=name, damage=fields["Damage"],
                    category=str(fields.get(CATEGORY_HEADER) or ""),
                    fire_rate=fields.get(RATE_HEADER),
                    firing_mode=str(fields["FiringMode"] or ""),
                    magazine_capacity=fields["弹夹容量"],
                    default_magazines=fields["弹夹数量"] if fields["弹夹数量"] is not None else 0,
                    default_loaded=fields["枪内剩余子弹数量"] if fields["枪内剩余子弹数量"] is not None else 0,
                    audio_label=COURSE_ALIASES.get(name.upper(), ""),
                )))
        finally:
            workbook.close()
        if not records:
            raise ValueError("Arms.xlsx 中没有可导入的武器。")
        columns = ", ".join(FIELDS)
        placeholders = ", ".join("?" for _ in FIELDS)
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM metadata WHERE key = 'arms_category_rate'").fetchone():
                return 0
            imported = 0
            if not conn.execute("SELECT 1 FROM metadata WHERE key = 'arms_workbook'").fetchone():
                cursor = conn.executemany(
                    f"INSERT OR IGNORE INTO weapons ({columns}) VALUES ({placeholders})", records,
                )
                imported = cursor.rowcount
                conn.execute("INSERT INTO metadata VALUES ('arms_workbook', ?)", (workbook_path.name,))
            elif extended:
                # Upgrade existing rows in place. Never reinsert deleted items or reset edits.
                conn.executemany(
                    """UPDATE weapons SET
                       category = CASE WHEN category = '' THEN :category ELSE category END,
                       fire_rate = COALESCE(fire_rate, :fire_rate)
                       WHERE name_key = :name_key AND audio_label = :audio_label""",
                    (dict(zip(FIELDS, record)) for record in records),
                )
            if extended:
                conn.execute("INSERT INTO metadata VALUES ('arms_category_rate', ?)", (workbook_path.name,))
            return imported

    def list(self, name: str = "", category: str | None = None,
             sort: str = "name", direction: str | None = None) -> list[Weapon]:
        if sort not in SORT_COLUMNS:
            raise ValueError("未知武器排序字段。")
        if direction is None:
            direction = "asc" if sort == "name" else "desc"
        if direction not in SORT_DIRECTIONS:
            raise ValueError("未知排序类型。")
        column = SORT_COLUMNS[sort]
        order = f"{column} {SORT_DIRECTIONS[direction]}"
        if sort != "name":
            order = f"{column} IS NULL, {order}, name_key ASC"
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""SELECT * FROM weapons
                WHERE instr(name_key, ?) > 0 AND (? IS NULL OR category = ?)
                ORDER BY {order}""",
                (normalize(name), category, category),
            )
            return [from_row(row) for row in rows]

    def get(self, weapon_id: int) -> Weapon | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM weapons WHERE id = ?", (weapon_id,)).fetchone()
            return from_row(row) if row else None

    def match(self, label: str) -> Weapon | None:
        key = normalize(label)
        if not key or key == "nogun":
            return None
        with self.db.connect() as conn:
            row = conn.execute(
                """SELECT * FROM weapons WHERE audio_label = ? OR name_key = ?
                   ORDER BY (audio_label = ?) DESC LIMIT 1""", (key, key, key),
            ).fetchone()
            return from_row(row) if row else None

    def save(self, weapon: Weapon) -> Weapon:
        fields = values(weapon)
        columns = ", ".join(FIELDS)
        placeholders = ", ".join("?" for _ in FIELDS)
        assignments = ", ".join(f"{column} = ?" for column in FIELDS)
        try:
            with self.db.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if weapon.id is None:
                    cursor = conn.execute(f"INSERT INTO weapons ({columns}) VALUES ({placeholders})", fields)
                    return replace(weapon, id=cursor.lastrowid, name=fields[0], audio_label=fields[-1])
                for item in conn.execute("SELECT magazines, loaded FROM inventory WHERE weapon_id = ?", (weapon.id,)):
                    try:
                        validate_ammo(weapon.magazine_capacity, item["magazines"], item["loaded"])
                    except ValueError as exc:
                        raise ValueError(f"修改后有库存弹量不符合新容量。{exc}") from exc
                cursor = conn.execute(f"UPDATE weapons SET {assignments} WHERE id = ?", (*fields, weapon.id))
                if not cursor.rowcount:
                    raise ValueError("该武器已被删除。")
                return replace(weapon, name=fields[0], audio_label=fields[-1])
        except sqlite3.IntegrityError as exc:
            raise ValueError("武器名称或音频标签已存在。") from exc

    def delete(self, weapon_id: int) -> None:
        with self.db.connect() as conn:
            conn.execute("DELETE FROM weapons WHERE id = ?", (weapon_id,))
