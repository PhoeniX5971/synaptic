"""Thought signatures: opaque tokens Gemini attaches to function calls and wants back.

Gemini 3 rejects a request whose current turn replays a function call without the
signature it was issued with. Signatures are kept in the response's `extensions`, keyed
by call ID and base64 encoded, so they survive history and session round-trips.
"""

import base64
from typing import Any, Optional

# Google's documented placeholder for function calls that never had a signature, such as
# calls made by another provider before a handoff. It skips validation for that call.
SKIP = b"skip_thought_signature_validator"


def pack(signatures: dict[str, Optional[bytes]]) -> dict[str, str]:
    """Signatures by call ID, ready for `extensions`. Calls without one are left out."""
    return {
        call_id: base64.b64encode(signature).decode("ascii")
        for call_id, signature in signatures.items()
        if signature
    }


def unpack(memory: Any, key: str) -> list[Optional[bytes]]:
    """The signature to send with each of `memory.tool_calls`, in order.

    A response this provider produced replays exactly what it was given. Anything else
    gets the placeholder on its first call, which is where the provider expects one.
    """
    saved = memory.extensions.get(key)
    calls = memory.tool_calls
    if not isinstance(saved, dict):
        return [SKIP if index == 0 else None for index in range(len(calls))]
    return [base64.b64decode(saved[call.id]) if call.id in saved else None for call in calls]
