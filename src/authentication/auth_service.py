"""Local Argon2id password authentication."""

import sqlite3

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from src.management.player import Player
from src.management.storage import Database
from src.management.weapon_service import normalize


class AuthService:
    def __init__(self, db: Database):
        self.db = db
        self.hasher = PasswordHasher()

    def register(self, username: str, password: str) -> Player:
        username = username.strip()
        if not 1 <= len(username) <= 40 or any(c.isspace() or not c.isprintable() for c in username):
            raise ValueError("账号应为 1–40 个字符，且不含空白字符。")
        if not 8 <= len(password) <= 256:
            raise ValueError("密码长度应为 8–256 个字符。")
        digest = self.hasher.hash(password)
        try:
            with self.db.connect() as conn:
                cursor = conn.execute(
                    "INSERT INTO users(username, username_key, password_hash) VALUES (?, ?, ?)",
                    (username, normalize(username), digest),
                )
                return Player(cursor.lastrowid, username)
        except sqlite3.IntegrityError as exc:
            raise ValueError("该账号已注册。") from exc

    def login(self, username: str, password: str) -> Player:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username_key = ?", (normalize(username),)).fetchone()
        if row is None:
            raise ValueError("账号或密码错误。")
        try:
            self.hasher.verify(row["password_hash"], password)
        except (InvalidHashError, VerificationError) as exc:
            raise ValueError("账号或密码错误。") from exc
        if self.hasher.check_needs_rehash(row["password_hash"]):
            new_digest = self.hasher.hash(password)
            with self.db.connect() as conn:
                conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_digest, row["id"]))
        return Player(row["id"], row["username"])
