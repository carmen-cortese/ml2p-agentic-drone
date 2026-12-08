import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from droneserver.llm import mcp_session
from droneserver.llm.agent import run_agent
from droneserver.llm.hooks import drone_state_enabled, one_call_per_turn
from droneserver.llm.mcp_session import CallRecord, McpTelemetryPoller
from droneserver.llm.providers import OpenAICompatibleSession, ToolSpec, resolve_model


@pytest.mark.parametrize("enabled", [False, True])
async def test_next_ollama_request_receives_landing_reply_and_cached_state(monkeypatch, enabled):
    monkeypatch.delenv("LLM_DRONE_STATE", raising=False)
    if enabled:
        monkeypatch.setenv("LLM_DRONE_STATE", "1")
    monkeypatch.setattr(mcp_session, "time", SimpleNamespace(time=lambda: 100.0))
    poller = McpTelemetryPoller("http://test")
    poll = AsyncMock(
        side_effect=[
            {"status": "success", "position": {}},
            {"status": "success", "armed": True},
            {"status": "success", "in_air": True},
        ]
    )
    monkeypatch.setattr(poller.session, "call_raw", poll)
    reply = {"status": "success", "message": "Landing initiated"}
    record = CallRecord(
        turn=1, seq=1, tool="land", arguments={}, started_at=99.0, wall_ms=1.0, status="success", result=reply
    )

    async def land_reply(*args, **kwargs):
        await poller.sample_once()
        return reply, record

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
        run = await run_agent(
            model,
            SimpleNamespace(call=call),
            tools,
            "system",
            "land",
            pre_tool_use=[one_call_per_turn],
            drone_state=poller.drone_state if drone_state_enabled() else None,
        )

    assert not run.error
    messages = [m for m in requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in messages] == ["landing", "disarm"]
    expected = {"status": "success", "message": "Landing initiated"}
    assert run.calls[0].result == expected
    if enabled:
        expected["drone_state"] = {"sampled_at_unix_s": 100.0, "armed": True, "in_air": True}
    assert json.loads(messages[0]["content"]) == expected
    gated_reply = json.loads(messages[1]["content"])
    assert gated_reply["status"] == "not_executed"
    assert "drone_state" not in gated_reply
    assert call.await_count == 1
    assert poll.await_count == 3


async def test_snapshot_keeps_last_full_poll_and_expires_unknowns(monkeypatch):
    now = 100.0
    monkeypatch.setattr(mcp_session, "time", SimpleNamespace(time=lambda: now))
    poller = McpTelemetryPoller("http://test")
    monkeypatch.setattr(
        poller.session,
        "call_raw",
        AsyncMock(
            side_effect=[
                {"status": "success", "position": {}},
                {"status": "success", "armed": False},
                {"status": "success"},
                {"status": "success", "position": {}},
            ]
        ),
    )

    unknown = {"sampled_at_unix_s": None, "armed": None, "in_air": None}
    assert poller.drone_state() == unknown
    await poller.sample_once()
    now += 1
    await poller.sample_once(full=False)
    assert poller.drone_state() == {"sampled_at_unix_s": 100.0, "armed": False, "in_air": None}
    now += 3
    assert poller.drone_state() == unknown
