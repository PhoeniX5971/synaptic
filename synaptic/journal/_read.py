"""Reading a journal back: totals, per-run summaries and resumable sessions."""

from typing import Any, Iterable

from .stores import Entry


TOKENS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens")


def usage(entries: Iterable[Entry]) -> dict[str, Any]:
    """Totals over any set of entries: calls, tokens, time, errors and retries."""
    total = {
        "runs": 0, "model_calls": 0, "model_errors": 0, "retries": 0,
        "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
        "cached_tokens": 0, "cache_write_tokens": 0, "cost": 0.0, "model_ms": 0,
        "tool_calls": 0, "tool_errors": 0, "tool_ms": 0,
    }
    for entry in entries:
        kind = entry.get("kind")
        if kind == "run_start":
            total["runs"] += 1
        elif kind == "model_response":
            total["model_calls"] += 1
            for name in TOKENS:
                total[name] += entry.get(name) or 0
            total["model_ms"] += entry.get("latency_ms") or 0
            total["cost"] += entry.get("cost") or 0.0
        elif kind == "model_error":
            total["model_errors"] += 1
            total["model_ms"] += entry.get("latency_ms") or 0
        elif kind == "retry":
            total["retries"] += 1
        elif kind in ("tool_result", "tool_error"):
            total["tool_calls"] += 1
            total["tool_errors"] += kind == "tool_error"
            total["tool_ms"] += entry.get("latency_ms") or 0
    return total


def runs(entries: Iterable[Entry]) -> list[dict[str, Any]]:
    """One summary per run_id, in the order runs first appear."""
    grouped: dict[str, list[Entry]] = {}
    for entry in entries:
        if entry.get("run_id"):
            grouped.setdefault(entry["run_id"], []).append(entry)
    summaries = []
    for run_id, items in grouped.items():
        ends = [item for item in items if item.get("kind") == "run_end"]
        summaries.append(
            {
                "run_id": run_id,
                "sessions": list(dict.fromkeys(i["session_id"] for i in items if i.get("session_id"))),
                "started": items[0]["at"],
                "ended": items[-1]["at"],
                "outcome": ends[-1].get("outcome") if ends else None,
                **usage(items),
            }
        )
    return summaries


def latest_session(entries: Iterable[Entry]):
    """The Session saved by the last snapshot among `entries`, or None."""
    from ..agent.session import Session

    snapshots = [entry for entry in entries if entry.get("kind") == "session_snapshot"]
    return Session.from_dict(snapshots[-1]["session"]) if snapshots else None
