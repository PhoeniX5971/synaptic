"""Where journal entries are kept. Implement `Store` to use any other database."""

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Optional, Protocol, runtime_checkable

Entry = dict[str, Any]
INDEXED = ("kind", "run_id", "session_id", "model_call_id", "call_id")


@runtime_checkable
class Store(Protocol):
    """Append-only storage. `read` returns matching entries in the order they were written."""

    def append(self, entry: Entry) -> None: ...

    def read(self, **filters: Any) -> list[Entry]: ...

    def close(self) -> None: ...


def matches(entry: Entry, filters: dict[str, Any]) -> bool:
    for key, wanted in filters.items():
        if wanted is None:
            continue
        value = entry.get(key)
        if isinstance(wanted, (list, tuple, set, frozenset)):
            if value not in wanted:
                return False
        elif value != wanted:
            return False
    return True


class MemoryStore:
    """Entries in a list: tests, notebooks and short-lived processes."""

    def __init__(self, entries: Optional[Iterable[Entry]] = None) -> None:
        self.entries: list[Entry] = list(entries or [])
        self._lock = threading.Lock()

    def append(self, entry: Entry) -> None:
        with self._lock:
            self.entries.append(entry)

    def read(self, **filters: Any) -> list[Entry]:
        with self._lock:
            return [dict(entry) for entry in self.entries if matches(entry, filters)]

    def close(self) -> None:
        pass


class JSONLStore:
    """One JSON object per line, appended and flushed on every entry."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file = self.path.open("a", encoding="utf-8")

    def append(self, entry: Entry) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    def read(self, **filters: Any) -> list[Entry]:
        with self._lock:
            self._file.flush()
            with self.path.open(encoding="utf-8") as source:
                entries = [json.loads(line) for line in source if line.strip()]
        return [entry for entry in entries if matches(entry, filters)]

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()


class SQLiteStore:
    """A single SQLite file, indexed by kind and by run, session and call IDs.

    Uses only the standard library. Safe to share between threads; each entry is
    committed as it is written.
    """

    def __init__(self, path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        columns = ", ".join(f"{name} TEXT" for name in INDEXED)
        self._db.execute(
            f"CREATE TABLE IF NOT EXISTS entries (seq INTEGER PRIMARY KEY AUTOINCREMENT, {columns}, data TEXT NOT NULL)"
        )
        for name in INDEXED:
            self._db.execute(f"CREATE INDEX IF NOT EXISTS entries_{name} ON entries ({name})")

    def append(self, entry: Entry) -> None:
        values = [entry.get(name) for name in INDEXED]
        marks = ", ".join("?" for _ in range(len(INDEXED) + 1))
        with self._lock:
            self._db.execute(
                f"INSERT INTO entries ({', '.join(INDEXED)}, data) VALUES ({marks})",
                [*values, json.dumps(entry, ensure_ascii=False)],
            )

    def read(self, **filters: Any) -> list[Entry]:
        where, values, rest = [], [], {}
        for key, wanted in filters.items():
            if wanted is None:
                continue
            if key in INDEXED and isinstance(wanted, str):
                where.append(f"{key} = ?")
                values.append(wanted)
            else:
                rest[key] = wanted
        query = "SELECT data FROM entries" + (" WHERE " + " AND ".join(where) if where else "")
        with self._lock:
            rows = self._db.execute(query + " ORDER BY seq", values).fetchall()
        entries = [json.loads(row[0]) for row in rows]
        return [entry for entry in entries if matches(entry, rest)]

    def close(self) -> None:
        with self._lock:
            self._db.close()


def open_store(target) -> Store:
    """A Store as given, or one opened from a path: `.jsonl` is a line file, else SQLite."""
    if isinstance(target, (str, Path)):
        return JSONLStore(target) if str(target).endswith(".jsonl") else SQLiteStore(target)
    return target
