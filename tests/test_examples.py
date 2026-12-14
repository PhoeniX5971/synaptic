"""The live examples run end to end against a scripted model, so they cannot rot."""

import asyncio
import importlib.util
import sys
from pathlib import Path

from synaptic import ResponseChunk, ResponseMem, ToolCall
from tests.test_tool_errors_and_guards import scripted

LIVE = Path(__file__).resolve().parents[1] / "examples" / "live"


def example(name):
    sys.path.insert(0, str(LIVE))
    try:
        spec = importlib.util.spec_from_file_location(f"example_{name}", LIVE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(LIVE))


class Chat:
    """Just the two Model methods the chat example uses."""

    def invoke(self, prompt):
        return ResponseMem("A window.", None, input_tokens=9, output_tokens=3)

    async def astream(self, prompt):
        for text, final in (("Like ", False), ("a desk.", False), ("Like a desk.", True)):
            yield ResponseChunk(text, is_final=final)


def test_chat_prints_a_reply_and_a_stream(capsys):
    asyncio.run(example("chat").main(Chat()))
    assert capsys.readouterr().out == "A window.\n[9 tokens in, 3 out]\n\nLike a desk.\n"


def test_agent_tools_runs_both_tools_and_answers(capsys):
    calls = [ToolCall("stock", {"item": "monitor"}, id="c1"), ToolCall("price", {"item": "Keyboard"}, id="c2")]
    asyncio.run(example("agent_tools").main(scripted([], calls, "Keyboards only: 147 euros.")))
    out = capsys.readouterr().out
    assert "<- 0" in out and "<- 49.0" in out and out.endswith("Keyboards only: 147 euros.\n")


def test_structured_ends_with_a_validated_result(capsys):
    verdict = {"sentiment": "mixed", "complaints": ["late"], "praise": ["sound"], "score": 4}
    asyncio.run(example("structured").main(scripted([], [ToolCall("final_answer", verdict, id="f1")])))
    assert '"score": 4' in capsys.readouterr().out


def test_journal_records_the_run_and_reports_usage(capsys, tmp_path):
    calls = [ToolCall("temperature", {"city": "Cairo"}, id="c1")]
    asyncio.run(example("journal").main(scripted([], calls, "Cairo."), str(tmp_path / "runs.db")))
    out = capsys.readouterr().out
    assert "tool_call" in out and "session_snapshot" in out and "1 tool calls" in out
