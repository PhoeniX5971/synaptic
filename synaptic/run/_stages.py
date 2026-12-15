"""Stage runner shared by Flow and Pipeline.

A stage is a plain callable or an agent. One plan drives the synchronous, awaited and
streamed runs, so events, journal entries, cancellation and pausing behave the same.
"""

import inspect
from typing import Any, AsyncIterator, Optional

from ..core._awaitables import require_sync
from ..core._execution_state import check_cancelled
from ..core.base import ResponseChunk
from ..logging import _bus
from ._stage_values import Waiting, as_prompt, chunk_result, is_agent, memory_result, plain, run_scope
from ._stage_values import snapshot, store, unwrap, with_context
from .scheduling import call_async


class Staged:
    """Runs stages in the order the subclass decides (`_first`, `_lookup`, `_advance`)."""

    scheduler: Any = None
    paused: Optional[dict] = None  # the waiting call and its stage, while a stage is paused
    _events: Any = None
    _held: Any = None  # the paused run's context

    @property
    def events(self):
        if self._events is None:
            from ..agent.events import EventBus  # the agent package imports this one

            self._events = EventBus()
        return self._events

    def on(self, event: str, fn):
        """Observe `stage_start(name, input)`, `stage_end(name, output)` and `paused(info)`."""
        return self.events.on(event, fn)

    def _plan(self, name, state, resume, context):
        """Yields what to do next; a driver sends back each stage's result."""
        if name is None:  # nothing to run
            return state
        for _ in range(self._limit()):  # type: ignore[attr-defined]
            stage = unwrap(self._lookup(name))  # type: ignore[attr-defined]
            if resume is None:
                if stage.prompt is not None:
                    state = stage.prompt(state, context)
                yield ("event", name, "stage_start", state, {"input": plain(state)})
            agent = is_agent(stage.step)
            step = stage.step if agent else with_context(stage.step, context)
            result = yield ("agent" if agent else "call", name, step, state, resume)
            resume = None
            if isinstance(result, Waiting):
                self.paused, self._held = {"stage": name, **result.info}, context
                yield ("event", name, "paused", self.paused, {})
                return None
            state, following = self._advance(name, result, context)  # type: ignore[attr-defined]
            if stage.save is not None:
                store(context, stage.save, state)
            yield ("event", name, "stage_end", state, {"output": plain(state), **snapshot(context)})
            if following is None:
                return state
            name = following
        raise RuntimeError(self._too_long())  # type: ignore[attr-defined]

    def _begin(self, state, start, resume, stage, context):
        """The plan for a new run, or for the paused stage with the context it held."""
        held, self._held = self._held, None
        if context is None:
            context = held if resume is not None and held is not None else {}
        if resume is None:
            self.paused = None
            name = start if start is not None else self._first()  # type: ignore[attr-defined]
            return self._plan(name, state, None, context)
        name = stage or (self.paused or {}).get("stage")
        if name is None:
            raise RuntimeError("No stage is paused; pass stage= to resume one after a restart")
        self.paused = None
        return self._plan(name, state, resume, context)

    def _observed(self, op):
        """Journal an event step; return what its observers receive."""
        from ..journal._journal import record

        _, name, event, value, entry = op
        record(event, None, **entry)
        return (event, value) if event == "paused" else (event, name, value)

    def run(
        self, state: Any = None, *, context=None, start=None, abort=None, _resume=None, _stage=None
    ) -> Any:
        """Run every stage in this thread. Returns the last output; None while paused.

        `context` is shared by every stage of this run: a step with a second parameter
        receives it and may change it. Without one, each run gets an empty dict.
        """
        plan = self._begin(state, start, _resume, _stage, context)
        with run_scope():
            result = None
            try:
                while True:
                    op = plan.send(result)
                    result = None
                    with _bus.current().scope(stage=op[1]):
                        if op[0] == "event":
                            self.events.emit(*self._observed(op))
                            continue
                        check_cancelled(abort)
                        _, name, step, value, resume = op
                        if op[0] == "agent":
                            memory = (
                                step.resume(resume[0], approve=resume[1], abort=abort)
                                if resume
                                else step.run(as_prompt(value), abort=abort)
                            )
                            result = memory_result(memory)
                        else:
                            result = step(value)
                            require_sync(result, self._sync_error(name))  # type: ignore[attr-defined]
            except StopIteration as done:
                return done.value

    async def astream(
        self, state: Any = None, *, context=None, start=None, abort=None, _resume=None, _stage=None
    ) -> AsyncIterator[ResponseChunk]:
        """Run every stage, yielding each agent stage's chunks with `extensions["stage"]`.

        `is_final` marks the end of one stage. The last output is in `self.result`.
        """
        plan = self._begin(state, start, _resume, _stage, context)
        self.result = None
        with run_scope():
            result = None
            try:
                while True:
                    op = plan.send(result)
                    result = None
                    with _bus.current().scope(stage=op[1]):
                        if op[0] == "event":
                            await self.events.aemit(*self._observed(op))
                            continue
                        check_cancelled(abort)
                        _, name, step, value, resume = op
                        if op[0] == "call":
                            result = await call_async(step, value, scheduler=self.scheduler)
                            if inspect.isawaitable(result):
                                result = await result
                            continue
                        source = (
                            step.astream_resume(resume[0], approve=resume[1], abort=abort)
                            if resume
                            else step.astream(as_prompt(value), abort=abort)
                        )
                        text: Any = ""
                        async for chunk in source:
                            chunk.extensions["stage"] = name
                            if chunk.is_final:
                                text = chunk_result(chunk, text)
                            yield chunk
                        result = text
            except StopIteration as done:
                self.result = done.value

    async def arun(self, state: Any = None, **options) -> Any:
        """`astream`, drained. Returns the last output; None while paused."""
        async for _ in self.astream(state, **options):
            pass
        return self.result

    def resume(self, value: Any = None, *, approve: Optional[bool] = None, stage=None, **options):
        """Continue from the paused stage; `value` and `approve` go to its agent.

        The run's context is kept while paused; pass `context=` after a restart.
        """
        return self.run(None, _resume=(value, approve), _stage=stage, **options)

    async def aresume(self, value: Any = None, *, approve: Optional[bool] = None, **options):
        return await self.arun(None, _resume=(value, approve), _stage=options.pop("stage", None), **options)

    def astream_resume(self, value: Any = None, *, approve: Optional[bool] = None, **options):
        return self.astream(None, _resume=(value, approve), _stage=options.pop("stage", None), **options)
