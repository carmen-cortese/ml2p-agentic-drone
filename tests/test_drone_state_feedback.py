import asyncio
import contextlib
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from droneserver.llm import runner
from droneserver.llm.agent import AgentRun, Limits, run_agent
from droneserver.llm.hooks import drone_state_enabled, one_call_per_turn
from droneserver.llm.mcp_session import CallRecord, McpTelemetryPoller
from droneserver.llm.providers import OpenAICompatibleSession, ToolSpec, resolve_model

REPLY = {"status": "success", "message": "Landing initiated"}
UNKNOWN = {"sampled_at_unix_s": None, "armed": None, "in_air": None}


class FakeSession:
    """The recorder's connection. ``read`` answers the state reads."""

    def __init__(self, read=None):
        self.read = read
        self.state_reads = []
        self.tasks = set()

    async def __aenter__(self):
        return self

    async def aclose(self):
        pass

    async def call_raw(self, tool, arguments, timeout_s):
        self.tasks.add(asyncio.current_task())
        return {"status": "success", "position": {}, "armed": True, "in_air": True}

    async def _invoke(self, tool, arguments, timeout_s):
        self.tasks.add(asyncio.current_task())
        self.state_reads.append(tool)
        return SimpleNamespace(isError=False, content=[], structuredContent=await self.read(tool))


@contextlib.asynccontextmanager
async def polling(session):
    poller = McpTelemetryPoller("http://test", interval_s=60)
    poller.session = session
    await poller.start()
    try:
        yield poller
    finally:
        await poller.stop()


@pytest.mark.parametrize("enabled", [False, True])
async def test_next_ollama_request_receives_landing_reply_and_fresh_state(monkeypatch, enabled):
    monkeypatch.delenv("LLM_DRONE_STATE", raising=False)
    if enabled:
        monkeypatch.setenv("LLM_DRONE_STATE", "1")
    armed = False
    returned_at = 0.0

    async def read(tool):
        return {"status": "success", "armed": armed, "in_air": armed}

    session = FakeSession(read)

    async def land_reply(*args, **kwargs):
        nonlocal armed, returned_at
        armed, returned_at = True, time.time()
        record = CallRecord(
            turn=1, seq=1, tool="land", arguments={}, started_at=99.0, wall_ms=1.0, status="success", result=REPLY
        )
        return REPLY, record

    call = AsyncMock(side_effect=land_reply)
    requests = []

    def ollama_response(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "tool_calls": [
                    {"id": "landing", "type": "function", "function": {"name": "land", "arguments": "{}"}},
                    {"id": "disarm", "type": "function", "function": {"name": "disarm_drone", "arguments": "{}"}},
                ],
            }
            return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]})
        message = {"role": "assistant", "content": "Landing in progress"}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})

    route = resolve_model("ollama:qwen3:1.7b", {"OLLAMA_API_KEY": "test"})
    model = OpenAICompatibleSession(route, "test")
    await model.aclose()
    async with httpx.AsyncClient(base_url="http://test/v1", transport=httpx.MockTransport(ollama_response)) as client:
        monkeypatch.setattr(model, "_http", client)
        tools = [ToolSpec(name, name, {"type": "object"}) for name in ("land", "disarm_drone")]
        async with polling(session) as poller:
            run = await run_agent(
                model,
                SimpleNamespace(call=call),
                tools,
                "system",
                "land",
                limits=Limits(max_tool_calls=1),
                pre_tool_use=[one_call_per_turn],
                drone_state=poller.drone_state if drone_state_enabled() else None,
            )

    assert not run.error
    messages = [m for m in requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in messages] == ["landing", "disarm"]
    assert [c.result for c in run.calls] == [REPLY]
    landing = json.loads(messages[0]["content"])
    if enabled:
        state = landing.pop("drone_state")
        assert state["sampled_at_unix_s"] >= round(returned_at, 3)
        assert (state["armed"], state["in_air"]) == (True, True)
    assert landing == REPLY
    assert session.state_reads == (["get_armed", "get_in_air"] if enabled else [])
    assert len(session.tasks) == 1, "only the polling task may use the recorder's session"
    assert len(poller.samples) == 1, "the reading must stay out of the recorded track"
    gated_reply = json.loads(messages[1]["content"])
    assert gated_reply["status"] == "not_executed"
    assert "drone_state" not in gated_reply
    assert call.await_count == 1


async def test_slow_read_gives_null_in_bounded_time(monkeypatch):
    monkeypatch.setattr(McpTelemetryPoller, "DRONE_STATE_TIMEOUT_S", 0.05)

    async def read(tool):
        await asyncio.sleep(0.3)
        return {"status": "success", "armed": True, "in_air": True}

    async with polling(FakeSession(read)) as poller:
        started = time.monotonic()
        assert await poller.drone_state() == UNKNOWN
        assert time.monotonic() - started < 0.25


async def test_failed_reads_give_null_and_the_next_one_recovers():
    broken = True

    async def read(tool):
        if broken and tool == "get_armed":
            raise RuntimeError("connection lost")
        if broken:
            return {"status": "rejected", "in_air": True}
        return {"status": "success", "armed": False, "in_air": False}

    async with polling(FakeSession(read)) as poller:
        assert await poller.drone_state() == UNKNOWN
        broken = False
        state = await poller.drone_state()
        assert (state["armed"], state["in_air"]) == (False, False)


async def test_read_is_skipped_when_it_could_starve_the_recorder():
    session = FakeSession()
    async with polling(session) as poller:
        poller._call_times.extend([time.monotonic()] * (poller.MAX_CALLS_PER_MINUTE - 1))
        assert await poller.drone_state() == UNKNOWN
    assert session.state_reads == []


@pytest.mark.parametrize(("recorder_key", "used"), [("recorder", True), ("", False), ("model", False)])
async def test_option_needs_a_separate_recorder_key(monkeypatch, tmp_path, recorder_key, used):
    monkeypatch.setenv("LLM_DRONE_STATE", "1")
    session = AsyncMock()
    session.list_tools.return_value = []
    agent = AsyncMock(return_value=AgentRun())
    monkeypatch.setattr(runner, "LiveMCPSession", lambda *a, **k: session)
    monkeypatch.setattr(runner, "McpTelemetryPoller", lambda *a: AsyncMock(samples=[]))
    monkeypatch.setattr(runner, "open_session", lambda *a, **k: AsyncMock(messages=[]))
    monkeypatch.setattr(runner, "run_agent", agent)
    monkeypatch.setattr(runner, "_settle", AsyncMock(return_value=""))
    monkeypatch.setattr(runner, "_write_trial_files", lambda *a: None)
    monkeypatch.setattr(runner, "_trial_origin", AsyncMock(return_value={"home": (0.0, 0.0)}))
    config = runner.SuiteConfig(
        url="http://x",
        api_key="model",
        recorder_api_key=recorder_key,
        model_spec="gpt-5.2",
        missions=["T1"],
        out_dir=tmp_path,
        reset_position_between_trials=False,
    )
    ctx = {**runner.DEFAULT_CONTEXT}
    await runner._run_trial(config, session, ctx, "land", "T1", 1, "test", lambda line: None)
    assert (agent.await_args.kwargs["drone_state"] is not None) is used
