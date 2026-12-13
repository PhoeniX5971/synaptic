"""Make journal entries JSON-safe and secret-free without truncating anything."""

import dataclasses
import math
import re
from typing import Any

SECRET = re.compile(
    r"password|secret|(?:access|refresh|auth|bearer)[_-]?token|^token$|authorization|api.?key|cookie",
    re.I,
)
# Content fields dropped when a journal is created with payloads=False.
PAYLOAD = {
    "prompt", "instructions", "context", "message", "text", "args", "result", "output", "reasoning",
    "tool_calls", "session", "partial", "params",
}


def clean(value: Any, secrets=(), payloads: bool = True, depth: int = 0) -> Any:
    """Convert to JSON-compatible data; redact secret-named keys and known secret strings."""
    if depth > 64:
        return "<too deeply nested>"
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            name = str(key)
            if not payloads and depth == 0 and name in PAYLOAD:
                continue
            out[name] = "[redacted]" if SECRET.search(name) else clean(item, secrets, True, depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        return [clean(item, secrets, True, depth + 1) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[redacted]")
        return value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": len(value)}
    if hasattr(value, "model_dump"):
        return clean(value.model_dump(mode="json"), secrets, True, depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return clean(dataclasses.asdict(value), secrets, True, depth + 1)
    if hasattr(value, "name") and hasattr(value, "args") and hasattr(value, "id"):
        return clean({"id": value.id, "name": value.name, "args": value.args}, secrets, True, depth)
    return f"<{type(value).__name__}>"
