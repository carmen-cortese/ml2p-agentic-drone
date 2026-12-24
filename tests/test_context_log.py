"""The per-turn context log (context_log.py) records exactly what the model was sent.

Runs the real OpenAI-compatible session against a fake HTTP server, so the
logged request is the body that would have gone over the wire, not a copy the
test assembled itself.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from droneserver.llm.agent import run_agent
from droneserver.llm.context_log import ContextLog
from droneserver.llm.hooks import one_call_per_turn
from droneserver.llm.mcp_session import CallRecord
from droneserver.llm.providers import OpenAICompatibleSession, ProviderError, ToolSpec, resolve_model

TOOLS = [
    ToolSpec(name=n, description=f"{n} tool", parameters={"type": "object", "properties": {}})
    for n in ("arm_drone", "takeoff", "land")
]


def _reply(message: dict) -> dict:
    return {
        "choices": [{"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _tool_call(i: int, name: str) -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}


class FakeServer:
    async def call(self, name, arguments, turn, seq, timeout_s):
        result = {"status": "success", "tool": name}
        record = CallRecord(
            turn=turn,
            seq=seq,
            tool=name,
            arguments=arguments,
            started_at=0.0,
            wall_ms=1.0,
            status="success",
            result=result,
        )
        return result, record


def _session(replies: list[dict], seen: list[dict]) -> OpenAICompatibleSession:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if not replies:
            return httpx.Response(400, json={"error": "no more scripted replies"})
        return httpx.Response(200, json=replies.pop(0))

    session = OpenAICompatibleSession(resolve_model("ollama:qwen3:4b", env={"OLLAMA_API_KEY": "unused"}), "test")
    session._http = httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(handler))
    return session


def _turns(path) -> list[dict]:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["record"] == "header"
    return [line for line in lines if line["record"] == "turn"]


def test_each_turn_logs_the_exact_request_and_reply(tmp_path):
    replies = [
        _reply({"role": "assistant", "content": "", "tool_calls": [_tool_call(1, "arm_drone")]}),
        _reply({"role": "assistant", "content": "MISSION COMPLETE"}),
    ]
    seen: list[dict] = []
    log = ContextLog(tmp_path, "T1_t1", header={"mission": "T1"})
    run = asyncio.run(
        run_agent(
            _session(replies, seen),
            FakeServer(),
            TOOLS,
            "system words",
            "fly",
            drone_state=lambda: {"armed": None, "in_air": None, "sampled_at_unix_s": None},
            on_context=log.record,
        )
    )
    assert run.stop_reason == "model declared the mission finished"
    assert log.errors == []

    turns = _turns(log.jsonl_path)
    assert [t["turn"] for t in turns] == [1, 2]
    # The logged request is byte-for-byte the body the server received.
    assert [t["request"] for t in turns] == seen
    assert turns[0]["reply"]["tool_calls"][0]["function"]["name"] == "arm_drone"
    assert turns[1]["reply"]["content"] == "MISSION COMPLETE"
    # Turn 2's request carries the drone state the model was shown in the tool reply.
    tool_message = turns[1]["request"]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"])["drone_state"] == {
        "armed": None,
        "in_air": None,
        "sampled_at_unix_s": None,
    }

    md = log.md_path.read_text(encoding="utf-8")
    assert "## Turn 1" in md and "## Turn 2" in md
    assert "system words" in md
    assert "Tools: unchanged (3" in md  # printed in full once, not again
    assert md.count("Full tool schemas") == 1
    assert "drone_state" in md


def test_trimmed_history_is_logged_as_the_model_saw_it(tmp_path):
    batch = [_tool_call(1, "arm_drone"), _tool_call(2, "takeoff"), _tool_call(3, "land")]
    replies = [
        _reply({"role": "assistant", "content": "", "tool_calls": batch}),
        _reply({"role": "assistant", "content": "MISSION COMPLETE"}),
    ]
    seen: list[dict] = []
    log = ContextLog(tmp_path, "T1_t1")
    asyncio.run(
        run_agent(
            _session(replies, seen),
            FakeServer(),
            TOOLS,
            "sys",
            "fly",
            pre_tool_use=[one_call_per_turn],
            trim_gated_history=True,
            on_context=log.record,
        )
    )
    turns = _turns(log.jsonl_path)
    # Turn 1's reply is logged as the model sent it: all three calls.
    assert len(turns[0]["reply"]["tool_calls"]) == 3
    # Turn 2's request shows the trimmed history: only the first call survives.
    assistant = [m for m in turns[1]["request"]["messages"] if m["role"] == "assistant"]
    assert len(assistant[-1]["tool_calls"]) == 1


def test_a_failed_request_is_still_logged(tmp_path):
    seen: list[dict] = []
    session = _session([], seen)
    session.MAX_ATTEMPTS = 1
    log = ContextLog(tmp_path, "T1_t1")
    run = asyncio.run(run_agent(session, FakeServer(), TOOLS, "sys", "fly", on_context=log.record))
    assert run.error and ProviderError.__name__ in run.error
    turns = _turns(log.jsonl_path)
    assert len(turns) == 1
    assert turns[0]["request"] == seen[0]
    assert turns[0]["reply"] is None
    assert "the request failed" in log.md_path.read_text(encoding="utf-8")


def test_a_log_that_cannot_be_written_never_stops_the_trial(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    log = ContextLog(blocker, "T1_t1")
    replies = [_reply({"role": "assistant", "content": "MISSION COMPLETE"})]
    run = asyncio.run(run_agent(_session(replies, []), FakeServer(), TOOLS, "sys", "fly", on_context=log.record))
    assert run.stop_reason == "model declared the mission finished"
    assert log.errors  # recorded, not raised


def test_header_records_the_switches(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_TOOL_ALLOWLIST", "arm_drone,takeoff,land")
    monkeypatch.setenv("LLM_ONE_CALL_PER_TURN", "1")
    log = ContextLog(tmp_path, "T1_t1", header={"model": "ollama:qwen3:4b"})
    header = json.loads(log.jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    assert header["switches"]["LLM_TOOL_ALLOWLIST"] == "arm_drone,takeoff,land"
    assert header["switches"]["LLM_ONE_CALL_PER_TURN"] == "1"
    assert header["switches"]["LLM_DRONE_STATE"] == ""
    md = log.md_path.read_text(encoding="utf-8")
    assert "`LLM_TOOL_ALLOWLIST` = `arm_drone,takeoff,land`" in md
