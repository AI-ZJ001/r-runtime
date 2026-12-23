"""Optional stdlib-only session persistence for multi-turn conversations."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

__all__ = [
    "InMemorySessionStore",
    "JsonFileSessionStore",
    "SQLiteSessionStore",
    "SessionStore",
    "StoredSession",
]

_MAX_FILE_SESSION_ID_BYTES = 200
_FILE_FORMAT_VERSION = 1


def _validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if "\0" in session_id:
        raise ValueError("session_id cannot contain NUL characters")
    if any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in session_id):
        raise ValueError("session_id cannot contain control characters")
    return session_id


def _validate_file_session_id(session_id: str) -> str:
    _validate_session_id(session_id)
    if (
        "/" in session_id
        or "\\" in session_id
        or (os.sep and os.sep in session_id)
        or (os.altsep and os.altsep in session_id)
        or ".." in session_id
        or session_id.startswith(".")
    ):
        raise ValueError(f"invalid session_id for file store: {session_id!r}")
    if len(session_id.encode("utf-8")) > _MAX_FILE_SESSION_ID_BYTES:
        raise ValueError(
            f"session_id exceeds {_MAX_FILE_SESSION_ID_BYTES} UTF-8 bytes"
        )
    return session_id


def _normalize_messages(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence of mappings")
    normalized: list[dict[str, Any]] = []
    for item in messages:
        if not isinstance(item, Mapping):
            raise TypeError("each message must be a mapping")
        normalized.append(dict(item))
    return normalized


def _validate_checkpoint(checkpoint: str | None) -> str | None:
    if checkpoint is not None and not isinstance(checkpoint, str):
        raise TypeError("checkpoint must be a string or None")
    return checkpoint


def _parse_messages(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError("stored session messages must be a list of JSON objects")
    return value


@dataclass(frozen=True)
class StoredSession:
    """Persisted multi-turn conversation messages and optional checkpoint."""

    session_id: str
    messages: list[dict[str, Any]] = field(repr=False)
    checkpoint: str | None = field(default=None, repr=False)


@runtime_checkable
class SessionStore(Protocol):
    """Protocol for persisting multi-turn conversation histories and checkpoints."""

    def load(self, session_id: str) -> StoredSession | None:
        """Load a stored session, or return ``None`` if it does not exist."""
        ...

    def save(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        checkpoint: str | None = None,
    ) -> None:
        """Persist ``messages`` and optional ``checkpoint`` for ``session_id``."""
        ...

    def delete(self, session_id: str) -> None:
        """Delete ``session_id`` if present (no-op if missing)."""
        ...

    def list_sessions(self) -> list[str]:
        """Return stored session IDs in sorted order."""
        ...


class InMemorySessionStore:
    """In-memory :class:`SessionStore` with deep-copy isolation on save and load."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, StoredSession] = {}

    def load(self, session_id: str) -> StoredSession | None:
        _validate_session_id(session_id)
        with self._lock:
            stored = self._sessions.get(session_id)
            if stored is None:
                return None
            return StoredSession(
                session_id=stored.session_id,
                messages=copy.deepcopy(stored.messages),
                checkpoint=stored.checkpoint,
            )

    def save(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        checkpoint: str | None = None,
    ) -> None:
        _validate_session_id(session_id)
        copied_messages = copy.deepcopy(_normalize_messages(messages))
        _validate_checkpoint(checkpoint)
        with self._lock:
            self._sessions[session_id] = StoredSession(
                session_id=session_id,
                messages=copied_messages,
                checkpoint=checkpoint,
            )

    def delete(self, session_id: str) -> None:
        _validate_session_id(session_id)
        with self._lock:
            self._sessions.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        with self._lock:
            return sorted(self._sessions.keys())


class JsonFileSessionStore:
    """File-per-session JSON :class:`SessionStore` with atomic writes.

    Session files are written via a temporary file and ``os.replace`` with
    ``0o600`` permissions on POSIX platforms because conversation histories
    may contain sensitive data.
    """

    def __init__(self, directory: str | Path) -> None:
        if isinstance(directory, str) and (not directory or "\0" in directory):
            raise ValueError("directory must be a valid path")
        self._directory = Path(directory)
        if self._directory.exists() and not self._directory.is_dir():
            raise NotADirectoryError(f"{self._directory} is not a directory")
        self._directory.mkdir(parents=True, exist_ok=True)

    @property
    def directory(self) -> Path:
        """Directory containing persisted ``<session_id>.json`` files."""
        return self._directory

    def _path_for(self, session_id: str) -> Path:
        _validate_file_session_id(session_id)
        filename = f"{session_id}.json"
        path = self._directory / filename
        if path.parent != self._directory or path.name != filename:
            raise ValueError(f"invalid session_id for file store: {session_id!r}")
        return path

    def load(self, session_id: str) -> StoredSession | None:
        path = self._path_for(session_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("stored session file must contain a JSON object")
        messages = _parse_messages(data.get("messages"))
        checkpoint = data.get("checkpoint")
        if checkpoint is not None and not isinstance(checkpoint, str):
            raise ValueError("stored session checkpoint must be a string or null")
        return StoredSession(
            session_id=session_id,
            messages=messages,
            checkpoint=checkpoint,
        )

    def save(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        checkpoint: str | None = None,
    ) -> None:
        target = self._path_for(session_id)
        normalized = _normalize_messages(messages)
        _validate_checkpoint(checkpoint)
        payload = json.dumps(
            {
                "version": _FILE_FORMAT_VERSION,
                "session_id": session_id,
                "messages": normalized,
                "checkpoint": checkpoint,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".session-",
            suffix=".tmp",
            dir=self._directory,
        )
        tmp_path = Path(tmp_name)
        try:
            if os.name == "posix":
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd = -1
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            if fd != -1:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def delete(self, session_id: str) -> None:
        path = self._path_for(session_id)
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def list_sessions(self) -> list[str]:
        if not self._directory.exists():
            return []
        sessions: list[str] = []
        for entry in self._directory.iterdir():
            if (
                entry.is_file()
                and entry.name.endswith(".json")
                and not entry.name.startswith(".")
            ):
                sessions.append(entry.name[:-5])
        return sorted(sessions)


class SQLiteSessionStore:
    """SQLite-backed :class:`SessionStore` using stdlib ``sqlite3``.

    Enables WAL journal mode for file-backed databases and supports ``:memory:``
    for ephemeral storage. Use as a context manager or call :meth:`close` when
    finished.
    """

    def __init__(self, path: str | Path) -> None:
        if isinstance(path, str):
            raw_path = path
        elif isinstance(path, os.PathLike):
            raw_path = os.fspath(path)
            if not isinstance(raw_path, str):
                raise TypeError("path must be a str or str PathLike")
        else:
            raise TypeError("path must be a str or Path")

        if not raw_path or "\0" in raw_path:
            raise ValueError("path must be a non-empty string without NUL characters")

        self._is_memory = raw_path == ":memory:"
        if self._is_memory:
            self._path: Path | str = ":memory:"
            conn = sqlite3.connect(":memory:")
        else:
            db_path = Path(raw_path)
            self._path = db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            existed = db_path.exists()
            conn = sqlite3.connect(str(db_path))
            if not existed and os.name == "posix":
                try:
                    os.chmod(db_path, 0o600)
                except OSError:
                    pass

        self._conn: sqlite3.Connection | None = conn
        try:
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA busy_timeout=5000")
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        messages_json TEXT NOT NULL,
                        checkpoint TEXT
                    )
                    """
                )
        except BaseException:
            self.close()
            raise

    @property
    def path(self) -> Path | str:
        """Database path, or ``':memory:'`` for an in-memory database."""
        return self._path

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteSessionStore is closed")
        return self._conn

    def close(self) -> None:
        """Close the underlying SQLite connection (idempotent)."""
        conn = self._conn
        if conn is not None:
            self._conn = None
            conn.close()

    def __enter__(self) -> Self:
        self._require_conn()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def load(self, session_id: str) -> StoredSession | None:
        conn = self._require_conn()
        _validate_session_id(session_id)
        row = conn.execute(
            "SELECT messages_json, checkpoint FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        messages = _parse_messages(json.loads(row[0]))
        checkpoint = row[1]
        if checkpoint is not None and not isinstance(checkpoint, str):
            raise ValueError("stored session checkpoint must be a string or null")
        return StoredSession(
            session_id=session_id,
            messages=messages,
            checkpoint=checkpoint,
        )

    def save(
        self,
        session_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        checkpoint: str | None = None,
    ) -> None:
        conn = self._require_conn()
        _validate_session_id(session_id)
        normalized = _normalize_messages(messages)
        _validate_checkpoint(checkpoint)
        messages_json = json.dumps(normalized, ensure_ascii=False, allow_nan=False)
        with conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, messages_json, checkpoint)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    checkpoint = excluded.checkpoint
                """,
                (session_id, messages_json, checkpoint),
            )

    def delete(self, session_id: str) -> None:
        conn = self._require_conn()
        _validate_session_id(session_id)
        with conn:
            conn.execute(
                "DELETE FROM sessions WHERE session_id = ?",
                (session_id,),
            )

    def list_sessions(self) -> list[str]:
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT session_id FROM sessions ORDER BY session_id ASC"
        ).fetchall()
        return [row[0] for row in rows]
