from dataclasses import dataclass

from ._stages import Staged
from typing import Any, Callable, Dict, List, Optional


@dataclass
class NodeResult:
    """
    Return value from a Flow node.

    output: the value passed as state to the next node.
    next:   name of the next node to execute. None means stop the flow.
    """

    output: Any
    next: Optional[str] = None


class Flow(Staged):
    """
    Simple directed agent graph.

    Nodes are callables with signature: (state) -> NodeResult | any
    - If a node returns a NodeResult, flow routes to NodeResult.next.
    - If a node returns anything else (or NodeResult.next is None), flow stops.
    - Nodes can be sync or async — arun() handles both transparently.

    Usage:
        flow = Flow()

        @flow.node("fetch")
        def fetch(state):
            result = researcher.invoke(state)
            return NodeResult(output=result.message, next="summarise")

        @flow.node("summarise")
        def summarise(state):
            result = writer.invoke(state)
            return NodeResult(output=result.message, next=None)

        flow.entry("fetch")
        final = flow.run("What is the capital of France?")

    Conditional routing:
        @flow.node("router")
        def router(state):
            r = classifier.invoke(state)
            return NodeResult(output=state, next="agent_a" if "A" in r.message else "agent_b")
    """

    def __init__(self, max_steps: int = 50, scheduler=None):
        self.scheduler = scheduler
        self._nodes: Dict[str, Callable] = {}
        self._next: Dict[str, Any] = {}
        self._entry: Optional[str] = None
        self.max_steps = max_steps

    def node(self, name: str) -> Callable:
        """Decorator that registers a callable as a named node."""

        def decorator(fn: Callable) -> Callable:
            self._nodes[name] = fn
            return fn

        return decorator

    def add(self, name: str, fn: Any, next: Any = None) -> None:
        """Register a node: a callable or an agent.

        `next` names the node that follows when the node does not return a NodeResult,
        as an agent never does. It may be a function of the node's output.
        """
        self._nodes[name] = fn
        if next is not None:
            self._next[name] = next

    def entry(self, name: str) -> None:
        """Set the entry-point node."""
        self._entry = name

    def _first(self) -> str:
        return self._resolve_entry()

    def _lookup(self, name: str) -> Callable:
        return self._get_node(name)

    def _limit(self) -> int:
        return self.max_steps

    def _advance(self, name: str, result: Any):
        """(state for the next node, its name or None to stop)."""
        if isinstance(result, NodeResult):
            return result.output, result.next
        following = self._next.get(name)
        return result, following(result) if callable(following) else following

    def _sync_error(self, name: str) -> str:
        return f"Node '{name}' is async — use arun() instead of run()."

    def _too_long(self) -> str:
        return (
            f"Flow exceeded max_steps={self.max_steps}. "
            "Increase max_steps or check for routing cycles."
        )

    def _resolve_entry(self) -> str:
        if self._entry is None:
            raise ValueError("No entry node set. Call flow.entry('node_name') first.")
        return self._entry

    def _get_node(self, name: str) -> Callable:
        if name not in self._nodes:
            raise ValueError(f"Node '{name}' not found. Registered nodes: {list(self._nodes)}")
        return self._nodes[name]


class Pipeline(Staged):
    """
    Linear sequence of steps — each step receives the previous step's output.

    Simpler than Flow when there's no branching needed.
    Steps can be sync or async callables.

    Usage:
        pipeline = Pipeline([
            lambda s: researcher.invoke(s).message,
            lambda s: writer.invoke(s).message,
            lambda s: reviewer.invoke(s).message,
        ])

        final = pipeline.run("Write a report on climate change.")
        final = await pipeline.arun("Write a report on climate change.")
    """

    def __init__(self, steps: List[Any], scheduler=None):
        self.scheduler = scheduler
        self.steps = steps

    def _named(self) -> Dict[str, Any]:
        """Stages by name: the name given in a (name, step) pair, otherwise step_N."""
        named: Dict[str, Any] = {}
        for index, step in enumerate(self.steps, 1):
            name, step = step if isinstance(step, tuple) else (f"step_{index}", step)
            if name in named:
                raise ValueError(f"Duplicate stage name '{name}'")
            named[name] = step
        return named

    def _first(self) -> Optional[str]:
        return next(iter(self._named()), None)

    def _lookup(self, name: str) -> Any:
        named = self._named()
        if name not in named:
            raise ValueError(f"Stage '{name}' not found. Stages: {list(named)}")
        return named[name]

    def _limit(self) -> int:
        return len(self.steps)

    def _advance(self, name: str, result: Any):
        names = list(self._named())
        position = names.index(name) + 1
        return result, names[position] if position < len(names) else None

    def _sync_error(self, name: str) -> str:
        return "Async step detected — use arun() instead of run()."

    def _too_long(self) -> str:
        return "Pipeline did not finish within its own steps"
