from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import stat
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch

import r_runtime.store as store_mod
from r_runtime.store import (
    InMemorySessionStore,
    JsonFileSessionStore,
    SQLiteSessionStore,
    SessionStore,
    StoredSession,
)


class StoreApiTests(unittest.TestCase):
    def test_module_exports(self):
        expected = {
            "InMemorySessionStore",
            "JsonFileSessionStore",
            "SQLiteSessionStore",
            "SessionStore",
            "StoredSession",
        }
        self.assertCountEqual(store_mod.__all__, expected)
        for name in expected:
            self.assertTrue(hasattr(store_mod, name))

    def test_stored_session_is_frozen_and_hides_sensitive_fields_in_repr(self):
        session = StoredSession(
            session_id="sess-1",
            messages=[{"role": "user", "content": "secret-message"}],
            checkpoint="secret-checkpoint",
        )
        self.assertEqual(session.session_id, "sess-1")
        self.assertEqual(session.messages, [{"role": "user", "content": "secret-message"}])
        self.assertEqual(session.checkpoint, "secret-checkpoint")
        self.assertNotIn("secret-message", repr(session))
        self.assertNotIn("secret-checkpoint", repr(session))
        with self.assertRaises(FrozenInstanceError):
            session.session_id = "other"  # type: ignore[misc]

        default_session = StoredSession(session_id="sess-2", messages=[])
        self.assertIsNone(default_session.checkpoint)


class SharedStoreContractTests(unittest.TestCase):
    @contextmanager
    def _all_stores(self) -> Iterator[list[tuple[str, SessionStore]]]:
        with tempfile.TemporaryDirectory() as tmp:
            json_dir = Path(tmp) / "json_sessions"
            sqlite_path = Path(tmp) / "sessions.sqlite3"
            stores: list[tuple[str, SessionStore]] = [
                ("in_memory", InMemorySessionStore()),
                ("json_file", JsonFileSessionStore(json_dir)),
                ("sqlite_memory", SQLiteSessionStore(":memory:")),
                ("sqlite_file", SQLiteSessionStore(sqlite_path)),
            ]
            try:
                yield stores
            finally:
                for _, store in stores:
                    if isinstance(store, SQLiteSessionStore):
                        store.close()

    def test_protocol_conformance(self):
        with self._all_stores() as stores:
            for name, store in stores:
                with self.subTest(store=name):
                    self.assertIsInstance(store, SessionStore)

    def test_save_load_overwrite_delete_and_list(self):
        with self._all_stores() as stores:
            for name, store in stores:
                with self.subTest(store=name):
                    self.assertIsNone(store.load("missing"))
                    self.assertEqual(store.list_sessions(), [])

                    first_messages = (
                        MappingProxyType({"role": "user", "content": "héllo 🌍"}),
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "name": "search", "arguments": {"q": "rust"}}
                            ],
                        },
                    )
                    store.save("beta", first_messages)
                    store.save("alpha", [])

                    self.assertEqual(store.list_sessions(), ["alpha", "beta"])

                    loaded_beta = store.load("beta")
                    self.assertEqual(
                        loaded_beta,
                        StoredSession(
                            session_id="beta",
                            messages=[
                                {"role": "user", "content": "héllo 🌍"},
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "c1",
                                            "name": "search",
                                            "arguments": {"q": "rust"},
                                        }
                                    ],
                                },
                            ],
                            checkpoint=None,
                        ),
                    )
                    self.assertEqual(
                        store.load("alpha"),
                        StoredSession(session_id="alpha", messages=[], checkpoint=None),
                    )

                    # Overwrite existing session
                    updated_messages = [{"role": "user", "content": "second turn"}]
                    store.save("beta", updated_messages)
                    self.assertEqual(
                        store.load("beta"),
                        StoredSession(
                            session_id="beta",
                            messages=updated_messages,
                            checkpoint=None,
                        ),
                    )

                    # Delete existing and missing sessions
                    store.delete("beta")
                    self.assertIsNone(store.load("beta"))
                    self.assertEqual(store.list_sessions(), ["alpha"])
                    store.delete("beta")  # no-op
                    store.delete("never-existed")  # no-op
                    self.assertEqual(store.list_sessions(), ["alpha"])

    def test_checkpoint_persistence_and_clearing(self):
        with self._all_stores() as stores:
            for name, store in stores:
                with self.subTest(store=name):
                    msgs = [{"role": "user", "content": "run task"}]
                    store.save("s1", msgs, checkpoint='{"turn": 3}')
                    loaded = store.load("s1")
                    self.assertIsNotNone(loaded)
                    assert loaded is not None
                    self.assertEqual(loaded.checkpoint, '{"turn": 3}')

                    # Update checkpoint
                    store.save("s1", msgs, checkpoint='{"turn": 4}')
                    loaded = store.load("s1")
                    assert loaded is not None
                    self.assertEqual(loaded.checkpoint, '{"turn": 4}')

                    # Clear checkpoint explicitly and via default None
                    store.save("s1", msgs)
                    loaded = store.load("s1")
                    assert loaded is not None
                    self.assertIsNone(loaded.checkpoint)

                    store.save("s1", msgs, checkpoint='{"turn": 5}')
                    store.save("s1", msgs, checkpoint=None)
                    loaded = store.load("s1")
                    assert loaded is not None
                    self.assertIsNone(loaded.checkpoint)

    def test_input_validation(self):
        with self._all_stores() as stores:
            for name, store in stores:
                with self.subTest(store=name):
                    for bad_id in ("", "   ", "a\0b", "a\nb", "a\rb", "a\x7fb", 123, None):
                        with self.assertRaises(ValueError):
                            store.save(bad_id, [])  # type: ignore[arg-type]
                        with self.assertRaises(ValueError):
                            store.load(bad_id)  # type: ignore[arg-type]
                        with self.assertRaises(ValueError):
                            store.delete(bad_id)  # type: ignore[arg-type]

                    for bad_messages in ("not-a-list", b"bytes", {"role": "user"}, [123], None):
                        with self.assertRaises(TypeError):
                            store.save("valid", bad_messages)  # type: ignore[arg-type]

                    with self.assertRaises(TypeError):
                        store.save("valid", [], checkpoint=123)  # type: ignore[arg-type]


class InMemorySessionStoreTests(unittest.TestCase):
    def test_deep_copy_isolation_on_save_and_load(self):
        store = InMemorySessionStore()
        nested = {"role": "user", "parts": [{"text": "original"}], "meta": {"a": 1}}
        messages = [nested]
        store.save("iso", messages, checkpoint="cp-1")

        # Mutate caller objects after save
        messages.append({"role": "assistant", "content": "injected"})
        nested["parts"][0]["text"] = "mutated-after-save"
        nested["meta"]["a"] = 999

        loaded_first = store.load("iso")
        assert loaded_first is not None
        self.assertEqual(
            loaded_first.messages,
            [{"role": "user", "parts": [{"text": "original"}], "meta": {"a": 1}}],
        )

        # Mutate returned messages after load
        loaded_first.messages.append({"role": "assistant", "content": "extra"})
        loaded_first.messages[0]["parts"][0]["text"] = "mutated-after-load"
        loaded_first.messages[0]["meta"]["a"] = 42

        loaded_second = store.load("iso")
        assert loaded_second is not None
        self.assertEqual(
            loaded_second.messages,
            [{"role": "user", "parts": [{"text": "original"}], "meta": {"a": 1}}],
        )
        self.assertEqual(loaded_second.checkpoint, "cp-1")


class JsonFileSessionStoreTests(unittest.TestCase):
    def test_path_traversal_and_invalid_session_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.json"
            outside.write_text('{"messages": [], "checkpoint": null}', encoding="utf-8")

            store = JsonFileSessionStore(root / "store")
            bad_ids = [
                "",
                "   ",
                ".",
                "..",
                "../outside",
                "..\\outside",
                "sub/session",
                "sub\\session",
                "a..b",
                ".hidden",
                "/etc/passwd",
                "bad\0id",
                "bad\nid",
                "bad\rid",
                "bad\tid",
                "bad\x1bid",
                "bad\x7fid",
                "bad\x85id",
                "x" * 201,
                "😀" * 51,
            ]
            for bad_id in bad_ids:
                with self.subTest(session_id=bad_id):
                    with self.assertRaises(ValueError):
                        store.save(bad_id, [{"role": "user", "content": "x"}])
                    with self.assertRaises(ValueError):
                        store.load(bad_id)
                    with self.assertRaises(ValueError):
                        store.delete(bad_id)

            # Outside file must remain untouched
            self.assertTrue(outside.exists())

    def test_permissions_and_persistence_across_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "nested" / "sessions"
            store = JsonFileSessionStore(store_dir)
            self.assertEqual(store.directory, store_dir)

            store.save("user_1.chat-2", [{"role": "user", "content": "hi"}], checkpoint="cp")
            session_file = store_dir / "user_1.chat-2.json"
            self.assertTrue(session_file.is_file())
            if os.name == "posix":
                mode = stat.S_IMODE(session_file.stat().st_mode)
                self.assertEqual(mode, 0o600)

            # Re-open from disk with a new store instance
            reopened = JsonFileSessionStore(store_dir)
            self.assertEqual(reopened.list_sessions(), ["user_1.chat-2"])
            self.assertEqual(
                reopened.load("user_1.chat-2"),
                StoredSession(
                    session_id="user_1.chat-2",
                    messages=[{"role": "user", "content": "hi"}],
                    checkpoint="cp",
                ),
            )

    def test_atomic_overwrite_and_failure_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "sessions"
            store = JsonFileSessionStore(store_dir)
            original_msgs = [{"role": "user", "content": "initial"}]
            store.save("s1", original_msgs, checkpoint="cp-1")

            # Normal overwrite uses os.replace and leaves no temp files
            with patch.object(store_mod.os, "replace", wraps=os.replace) as mock_replace:
                store.save("s1", [{"role": "user", "content": "updated"}], checkpoint="cp-2")
                self.assertEqual(mock_replace.call_count, 1)
            self.assertEqual(
                [p.name for p in store_dir.iterdir()],
                ["s1.json"],
            )

            # Failure during os.replace leaves previous data intact and cleans temp file
            with patch.object(store_mod.os, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    store.save("s1", [{"role": "user", "content": "broken"}])
            self.assertEqual(
                [p.name for p in store_dir.iterdir()],
                ["s1.json"],
            )
            self.assertEqual(
                store.load("s1"),
                StoredSession(
                    session_id="s1",
                    messages=[{"role": "user", "content": "updated"}],
                    checkpoint="cp-2",
                ),
            )

            # Non-JSON-serializable or NaN payloads fail before touching existing file
            with self.assertRaises(ValueError):
                store.save("s1", [{"role": "user", "value": float("nan")}])
            with self.assertRaises(TypeError):
                store.save("s1", [{"role": "user", "bad": object()}])
            self.assertEqual(
                [p.name for p in store_dir.iterdir()],
                ["s1.json"],
            )
            self.assertEqual(
                store.load("s1"),
                StoredSession(
                    session_id="s1",
                    messages=[{"role": "user", "content": "updated"}],
                    checkpoint="cp-2",
                ),
            )

    def test_list_ignores_hidden_non_json_and_directories_and_rejects_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_dir = Path(tmp) / "sessions"
            store = JsonFileSessionStore(store_dir)
            store.save("valid", [])
            (store_dir / ".session-leftover.tmp").write_text("x", encoding="utf-8")
            (store_dir / ".hidden.json").write_text("{}", encoding="utf-8")
            (store_dir / "notes.txt").write_text("hello", encoding="utf-8")
            (store_dir / "subdir.json").mkdir()

            self.assertEqual(store.list_sessions(), ["valid"])

            (store_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                store.load("corrupt")

            (store_dir / "bad_schema.json").write_text('{"messages": "oops"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                store.load("bad_schema")

            (store_dir / "bad_cp.json").write_text(
                '{"messages": [], "checkpoint": 42}', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                store.load("bad_cp")

    def test_directory_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            regular_file = Path(tmp) / "not-a-dir"
            regular_file.write_text("x", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                JsonFileSessionStore(regular_file)
            with self.assertRaises(ValueError):
                JsonFileSessionStore("")
            with self.assertRaises(ValueError):
                JsonFileSessionStore("bad\0dir")


class SQLiteSessionStoreTests(unittest.TestCase):
    def test_file_persistence_across_reopen_wal_mode_and_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "nested" / "sessions.db"
            with SQLiteSessionStore(db_path) as store:
                self.assertEqual(store.path, db_path)
                store.save("s1", [{"role": "user", "content": "turn 1"}], checkpoint="cp-1")
                store.save("s2", [{"role": "user", "content": "other"}])

                # Verify WAL mode is active for file-backed SQLite
                assert store._conn is not None
                mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(mode.lower(), "wal")

            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(db_path.stat().st_mode), 0o600)

            # Reopen and verify persistence
            with SQLiteSessionStore(db_path) as reopened:
                self.assertEqual(reopened.list_sessions(), ["s1", "s2"])
                self.assertEqual(
                    reopened.load("s1"),
                    StoredSession(
                        session_id="s1",
                        messages=[{"role": "user", "content": "turn 1"}],
                        checkpoint="cp-1",
                    ),
                )
                reopened.save("s1", [{"role": "user", "content": "turn 2"}], checkpoint=None)
                reopened.delete("s2")

            with SQLiteSessionStore(db_path) as reopened2:
                self.assertEqual(reopened2.list_sessions(), ["s1"])
                self.assertEqual(
                    reopened2.load("s1"),
                    StoredSession(
                        session_id="s1",
                        messages=[{"role": "user", "content": "turn 2"}],
                        checkpoint=None,
                    ),
                )

    def test_memory_mode_with_str_and_path(self):
        for target in (":memory:", Path(":memory:")):
            with self.subTest(target=target):
                with SQLiteSessionStore(target) as store:
                    self.assertEqual(store.path, ":memory:")
                    assert store._conn is not None
                    mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
                    self.assertEqual(mode.lower(), "memory")
                    store.save("mem-1", [{"role": "user", "content": "hi"}], checkpoint="cp")
                    self.assertEqual(store.list_sessions(), ["mem-1"])
                    self.assertEqual(
                        store.load("mem-1"),
                        StoredSession(
                            session_id="mem-1",
                            messages=[{"role": "user", "content": "hi"}],
                            checkpoint="cp",
                        ),
                    )

    def test_close_idempotency_and_context_manager_lifecycle(self):
        store = SQLiteSessionStore(":memory:")
        store.save("s1", [])
        store.close()
        store.close()  # idempotent

        with self.assertRaises(RuntimeError):
            store.load("s1")
        with self.assertRaises(RuntimeError):
            store.save("s1", [])
        with self.assertRaises(RuntimeError):
            store.delete("s1")
        with self.assertRaises(RuntimeError):
            store.list_sessions()
        with self.assertRaises(RuntimeError):
            with store:
                pass

        # Context manager closes cleanly even on exception
        cm_store = SQLiteSessionStore(":memory:")
        with self.assertRaisesRegex(KeyError, "boom"):
            with cm_store:
                cm_store.save("s1", [])
                raise KeyError("boom")
        with self.assertRaises(RuntimeError):
            cm_store.list_sessions()

    def test_parameterized_queries_resist_sql_injection(self):
        with SQLiteSessionStore(":memory:") as store:
            store.save("safe", [{"role": "user", "content": "keep"}])
            evil_id = "x'; DROP TABLE sessions; --"
            store.save(evil_id, [{"role": "user", "content": "payload"}], checkpoint="cp")
            self.assertEqual(store.list_sessions(), ["safe", evil_id])
            self.assertEqual(
                store.load(evil_id),
                StoredSession(
                    session_id=evil_id,
                    messages=[{"role": "user", "content": "payload"}],
                    checkpoint="cp",
                ),
            )
            store.delete(evil_id)
            self.assertEqual(store.list_sessions(), ["safe"])

    def test_path_validation_and_bad_json_rejected(self):
        with self.assertRaises(ValueError):
            SQLiteSessionStore("")
        with self.assertRaises(ValueError):
            SQLiteSessionStore("bad\0path.db")
        with self.assertRaises(TypeError):
            SQLiteSessionStore(123)  # type: ignore[arg-type]

        with SQLiteSessionStore(":memory:") as store:
            store.save("s1", [{"role": "user", "content": "ok"}])
            with self.assertRaises(ValueError):
                store.save("s1", [{"role": "user", "value": float("nan")}])
            with self.assertRaises(TypeError):
                store.save("s1", [{"role": "user", "bad": object()}])
            self.assertEqual(
                store.load("s1"),
                StoredSession(
                    session_id="s1",
                    messages=[{"role": "user", "content": "ok"}],
                    checkpoint=None,
                ),
            )


if __name__ == "__main__":
    unittest.main()
