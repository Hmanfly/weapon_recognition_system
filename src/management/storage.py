"""SQLite schema and transaction boundaries for the local presentation app."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    username_key TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS weapons (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    damage REAL,
    fire_rate REAL,
    firing_mode TEXT NOT NULL,
    magazine_capacity INTEGER,
    default_magazines INTEGER NOT NULL CHECK(default_magazines >= 0),
    default_loaded INTEGER NOT NULL CHECK(default_loaded >= 0),
    audio_label TEXT NOT NULL DEFAULT ''
);
CREATE UNIQUE INDEX IF NOT EXISTS weapons_audio_label
    ON weapons(audio_label) WHERE audio_label <> '';
CREATE TABLE IF NOT EXISTS inventory (
    player_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    weapon_id INTEGER NOT NULL REFERENCES weapons(id) ON DELETE CASCADE,
    magazines INTEGER NOT NULL CHECK(magazines >= 0),
    loaded INTEGER NOT NULL CHECK(loaded >= 0),
    PRIMARY KEY(player_id, weapon_id)
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    audio_filename TEXT NOT NULL,
    created_at TEXT NOT NULL,
    model TEXT NOT NULL,
    label TEXT NOT NULL,
    score REAL,
    score_type TEXT NOT NULL,
    distance TEXT,
    weapon_name TEXT,
    inventory_match INTEGER NOT NULL,
    ammo_remaining INTEGER
);
CREATE INDEX IF NOT EXISTS history_player_time
    ON history(player_id, id DESC);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=8.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()
