"""Opt-in persistence: record everything a run did to a store you choose.

    import synaptic
    journal = synaptic.persist("runs.db")      # SQLite; "runs.jsonl" for a line file
    ...run models and agents as usual...
    journal.entries(session_id=session.id)
"""

from ._journal import Journal, JournalError, current, persist, record
from ._read import latest_session, runs, usage
from .buffered import Buffered
from .stores import JSONLStore, MemoryStore, SQLiteStore, Store

__all__ = [
    "Journal",
    "JournalError",
    "persist",
    "current",
    "record",
    "Store",
    "MemoryStore",
    "JSONLStore",
    "SQLiteStore",
    "Buffered",
    "usage",
    "runs",
    "latest_session",
]
