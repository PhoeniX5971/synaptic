from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .history import History
    from ..tool import Tool
    from ..capabilities import Capabilities
import enum

from .memory import ResponseMem
from .._metadata import finish_reason as normalize_finish


class ResponseFormat(enum.StrEnum):
    JSON = "json"
    NONE = "none"


@dataclass
class ToolCallArgsDelta:
    """Partial tool-call argument fragment streamed before the call completes."""

    name: str
    delta: str  # this token's fragment
    snapshot: str  # full args accumulated so far


@dataclass
class ResponseChunk:
    """Chunk emitted by async stream."""

    text: str
    is_final: bool = False
    function_call: Optional[Any] = None
    tool_call_delta: Optional[ToolCallArgsDelta] = None
    finish_reason: Optional[str] = None  # "stop" | "tool_calls" | "max_tokens"
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    final: bool = False
    extensions: dict[str, Any] = field(default_factory=dict)
    reasoning_tokens: Optional[int] = None  # Part of output_tokens spent reasoning.
    cached_tokens: Optional[int] = None  # Part of input_tokens read from the prompt cache.
    cache_write_tokens: Optional[int] = None  # Part of input_tokens written to the cache.
    reasoning: str = ""  # The model's reasoning text: a piece, or all of it on the final chunk.

    def __post_init__(self):
        self.extensions = dict(self.extensions)
        self.finish_reason = normalize_finish(self.finish_reason, self.extensions)


from ...providers._lifecycle import AdapterLifecycle


class BaseModel(AdapterLifecycle, ABC):
    # True asks the provider to cache the prompt where that must be requested; a string
    # is also sent as the provider's cache-affinity key where one exists.
    prompt_cache: Any = None
    history: "History | None"
    bound_tools: list["Tool"]
    synaptic_tools: list["Tool"]
    instructions: str
    temperature: float
    max_tokens: int
    response_format: ResponseFormat
    response_schema: Any
    capabilities: "Capabilities"

    def _invalidate_tools(self):
        raise NotImplementedError

    @abstractmethod
    def invoke(self, prompt: Optional[str], **kwargs) -> ResponseMem:
        pass

    async def astream(self, prompt: Optional[str], **kwargs):
        raise NotImplementedError("Provider does not support asynchronous streaming")
        yield
