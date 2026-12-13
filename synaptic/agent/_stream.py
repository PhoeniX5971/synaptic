"""Streaming driver for the agent loop; `arun` is this stream, drained."""

import asyncio
import time
from datetime import datetime, timezone
from typing import AsyncIterator, Optional

from ..core._completion import Completion
from ..core._execution_state import ExecutionState, Pause
from ..core._ownership import guarded
from ..core._runner import astream as model_stream
from ..core.base import ResponseChunk, ResponseMem
from ..signal.collector import collect as _signal_collect
from ..signal.dsl import build_dsl_instructions
from ._control import AgentControl
from ._lifecycle import advance
from ._pause import settle
from ._loop import turns


class AgentStream(AgentControl):
    @guarded
    async def astream(
        self, prompt: Optional[str], role: str = "user", abort=None, **kwargs
    ) -> AsyncIterator[ResponseChunk]:
        self._start()
        done: list = []
        failure: Optional[BaseException] = None
        drive = self._drive(prompt, role, abort, done, kwargs)
        try:
            async for chunk in drive:
                yield chunk
        except Pause as pause:
            failure = pause
            waiting = self._paused()
            await self.events.aemit("paused", waiting.paused)
            yield ResponseChunk("", is_final=True, extensions={"paused": waiting.paused})
        except BaseException as error:
            # A consumer that stops reading once the result exists has a completed run.
            failure = None if isinstance(error, GeneratorExit) and done else error
            raise
        finally:
            try:
                await drive.aclose()  # An early consumer close must reach the provider stream.
            finally:
                self._finish(failure)

    @guarded
    async def arun(
        self, prompt: Optional[str], role: str = "user", abort=None, **kwargs
    ) -> ResponseMem:
        self._start()
        failure: Optional[BaseException] = None
        try:
            done: list = []
            async for _ in self._drive(prompt, role, abort, done, kwargs):
                pass
            return done[0]
        except Pause as pause:
            failure = pause
            waiting = self._paused()
            await self.events.aemit("paused", waiting.paused)
            return waiting
        except BaseException as error:
            failure = error
            raise
        finally:
            self._finish(failure)

    async def _drive(self, prompt, role, abort, done, kwargs):
        """Step the loop, streaming each model call and awaiting each tool batch."""
        media = kwargs.pop("images", None), kwargs.pop("audio", None)
        loop = turns(self, prompt, role, *media, abort, kwargs.pop("_resume", None))
        try:
            await self._aflush()
            step, result = advance(loop, None)
            while step:
                if step[0] == "model":
                    holder: list = []
                    model_step = self._model_step(step[1], abort, holder, kwargs)
                    try:
                        async for chunk in model_step:
                            yield chunk
                    finally:
                        await model_step.aclose()
                    reply = holder[0]
                elif step[0] == "emit":
                    reply = await self.events.aemit(*step[1:])
                elif step[0] == "turn":
                    for extension in self.extensions:
                        reply = await extension.abefore_turn()
                else:
                    try:
                        if step[0] == "resume":
                            calls = settle(self, step[1], *step[2])
                            await self._atool_results(calls, step[1], abort, announce=False)
                        else:
                            await self._atool_results(step[1].tool_calls, step[1], abort)
                    finally:
                        await self._aflush()
                    reply = None
                step, result = advance(loop, reply)
            done.append(result)
            if result.output_name:
                await self.events.aemit("final", result.output_name, result.output)
                extra = {"output_name": result.output_name, "output": result.output}
                yield ResponseChunk("", is_final=True, extensions=extra)
        finally:
            loop.close()

    async def _model_step(self, role, abort, holder, kwargs):
        started, attempt = time.monotonic(), 0
        while True:
            completion, final_seen, emitted, pause = Completion(), False, False, None
            created = datetime.now().astimezone(timezone.utc)
            if self._text_mode:
                self.model.instructions = self._compose() + build_dsl_instructions(
                    self._turn_tools.values()
                )
            source = model_stream(
                self.model, prompt=None, role=role, abort=abort, autorun=False, automem=False, **kwargs
            )
            if self.signals:
                source = _signal_collect(source, self.signals, self._text_mode, self._dsl_parser)
            try:
                async for chunk in source:
                    emitted = True
                    if abort and abort.is_set():
                        raise asyncio.CancelledError()
                    completion.add(chunk)
                    final_seen = final_seen or bool(chunk.final)
                    if not chunk.is_final and chunk.text:
                        await self.events.aemit("text_delta", chunk.text)
                    if not chunk.is_final and chunk.reasoning:
                        await self.events.aemit("reasoning_delta", chunk.reasoning)
                    yield chunk
            except BaseException as error:
                # Only a call that produced nothing may be repeated; output is never replayed.
                pause = self._retry_pause(error, emitted, attempt, started)
                if pause is None and not emitted and self._fall_back(error):
                    pause, attempt, started = 0.0, -1, time.monotonic()
                if pause is None:
                    if emitted:  # Nothing arrived: leave history clean, as run() does.
                        partial = completion.memory(created)
                        ExecutionState(partial, abort).interrupt(error)
                        self.session.history.add(partial)
                    raise
            finally:
                close = getattr(source, "aclose", None)
                if close:
                    await close()
            if pause is None:
                break
            await asyncio.sleep(pause)
            attempt += 1
        memory = completion.memory(created)
        memory.latency_ms = getattr(self.model.last_response, "latency_ms", None)
        holder.append((memory, final_seen))
