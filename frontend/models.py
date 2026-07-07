"""SQLite user model helpers for the Flask frontend.

The frontend owns authentication because it is the browser-facing service.
FastAPI remains focused on retrieval and generation. SQLite keeps the defense
demo simple while still showing proper security practice: users are persisted,
passwords are hashed, and account actions are auditable through one table.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask_login import UserMixin
from werkzeug.security import generate_password_hash

from core.config import get_settings

DEFAULT_DB_PATH = get_settings().resolve_path(Path("data/app_users.sqlite3"))


@dataclass
class AppUser(UserMixin):
    id: int
    username: str
    email: str
    password_hash: str
    role: str
    created_at: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def db_path() -> Path:
    configured = os.getenv("USER_DB_PATH")
    if configured:
        return get_settings().resolve_path(Path(configured))
    return DEFAULT_DB_PATH


def connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    # Enable cascade deletes so removing a user or conversation also removes its
    # dependent rows. SQLite requires this per-connection.
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db() -> None:
    with connect() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            )
            """
        )
        # Per-user conversations and their messages. Assistant messages also
        # store their sources JSON so a reloaded chat keeps its citations.
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
            )
            """
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (conversation_id, id)"
        )
        db.commit()


def row_to_user(row: sqlite3.Row | None) -> AppUser | None:
    if row is None:
        return None
    return AppUser(
        id=int(row["id"]),
        username=row["username"],
        email=row["email"] or "",
        password_hash=row["password_hash"],
        role=row["role"],
        created_at=row["created_at"],
    )


def get_user_by_id(user_id: str | int) -> AppUser | None:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
    return row_to_user(row)


def get_user_by_username(username: str) -> AppUser | None:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    return row_to_user(row)


def count_users() -> int:
    with connect() as db:
        row = db.execute("SELECT COUNT(*) AS total FROM users").fetchone()
    return int(row["total"])


def count_admins() -> int:
    with connect() as db:
        row = db.execute("SELECT COUNT(*) AS total FROM users WHERE role = 'admin'").fetchone()
    return int(row["total"])


def create_user(username: str, email: str, password: str, role: str = "user") -> tuple[bool, str, AppUser | None]:
    username = username.strip()
    email = email.strip().lower()
    if role not in {"user", "admin"}:
        role = "user"
    if len(username) < 3:
        return False, "Username must be at least 3 characters.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters.", None

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with connect() as db:
            cursor = db.execute(
                """
                INSERT INTO users (username, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, email or None, generate_password_hash(password), role, created_at),
            )
            db.commit()
            user_id = cursor.lastrowid
        return True, "User created.", get_user_by_id(user_id)
    except sqlite3.IntegrityError:
        return False, "Username or email already exists.", None


def list_users() -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT id, username, email, role, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_user(user_id: int, acting_user_id: int) -> tuple[bool, str]:
    user = get_user_by_id(user_id)
    if user is None:
        return False, "User not found."
    if user.id == acting_user_id:
        return False, "You cannot delete your own active account."
    if user.is_admin and count_admins() <= 1:
        return False, "You cannot delete the last admin account."
    with connect() as db:
        db.execute("DELETE FROM users WHERE id = ?", (user_id,))
        db.commit()
    return True, "User deleted."


def update_password(user_id: int, new_password: str) -> tuple[bool, str]:
    if len(new_password) < 6:
        return False, "Password must be at least 6 characters."
    with connect() as db:
        db.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), user_id),
        )
        db.commit()
    return True, "Password updated."


def ensure_admin_user() -> None:
    """Create the initial admin from `.env` when the database is empty."""

    if count_users() > 0:
        return
    username = os.getenv("APP_USERNAME", "admin")
    email = os.getenv("APP_EMAIL", "admin@example.com")
    password = os.getenv("APP_PASSWORD", "admin123")
    create_user(username=username, email=email, password=password, role="admin")


# ---------------------------------------------------------------------------
# Conversations and messages (per-user chat history / recall)
# ---------------------------------------------------------------------------


def _owns_conversation(db: sqlite3.Connection, conversation_id: int, user_id: int) -> bool:
    row = db.execute("SELECT user_id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return row is not None and int(row["user_id"]) == int(user_id)


def create_conversation(user_id: int, title: str = "New chat") -> int:
    title = (title or "New chat").strip()[:120] or "New chat"
    now = _now()
    with connect() as db:
        cursor = db.execute(
            "INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, title, now, now),
        )
        db.commit()
        return int(cursor.lastrowid)


def list_conversations(user_id: int) -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(conversation_id: int, user_id: int) -> dict[str, Any] | None:
    with connect() as db:
        conv = db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if conv is None:
            return None
        rows = db.execute(
            "SELECT id, role, content, sources, created_at FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()
    messages: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {
            "id": int(row["id"]),
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }
        if row["sources"]:
            try:
                item["sources"] = json.loads(row["sources"])
            except (ValueError, TypeError):
                item["sources"] = []
        messages.append(item)
    return {"conversation": dict(conv), "messages": messages}


def add_message(
    conversation_id: int,
    user_id: int,
    role: str,
    content: str,
    sources: Any | None = None,
) -> bool:
    role = role if role in {"user", "assistant"} else "assistant"
    now = _now()
    with connect() as db:
        if not _owns_conversation(db, conversation_id, user_id):
            return False
        db.execute(
            "INSERT INTO messages (conversation_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, json.dumps(sources) if sources is not None else None, now),
        )
        db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        db.commit()
    return True


def recent_history(conversation_id: int, user_id: int, limit: int = 6) -> list[dict[str, str]]:
    """Return the most recent prior turns (oldest-first) for LLM context."""

    with connect() as db:
        if not _owns_conversation(db, conversation_id, user_id):
            return []
        rows = db.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]


def rename_conversation(conversation_id: int, user_id: int, title: str) -> bool:
    title = (title or "").strip()[:120]
    if not title:
        return False
    with connect() as db:
        if not _owns_conversation(db, conversation_id, user_id):
            return False
        db.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conversation_id))
        db.commit()
    return True


def delete_conversation(conversation_id: int, user_id: int) -> bool:
    with connect() as db:
        if not _owns_conversation(db, conversation_id, user_id):
            return False
        db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        db.commit()
    return True
