"""``LLM_FINISH_CHECK``: a reply that neither acts nor finishes, and what the model is sent."""

import json

import httpx
import pytest

from droneserver.llm.agent import run_agent, transcript_lines
from droneserver.llm.hooks import FINISH_REMINDER, MAX_FINISH_REMINDERS
from droneserver.llm.providers import AnthropicSession, OpenAICompatibleSession, ToolSpec, resolve_model
from tests.test_harness_cancel_scope_crash import CrashSession

TOOLS = [ToolSpec("takeoff", "take off", {"type": "object", "properties": {}})]
CALL = {"id": "1", "type": "function", "function": {"name": "takeoff", "arguments": "{}"}}
TEXT_CALL = '{"name": "land", "arguments": {}} </tool_call>'
DONE = "MISSION COMPLETE\nLanded."


async def _fly(replies, **options):
    """The real loop and the real session over a canned HTTP server; returns the run and every request."""
    sent: list[bytes] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        reply = replies[len(sent) - 1]
        message = {"role": "assistant", "content": "", "tool_calls": [reply]} if reply is CALL else {"content": reply}
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", **message}}]})

    model = OpenAICompatibleSession(resolve_model("openai:gpt-5.2", {"OPENAI_API_KEY": "x"}), "x")
    model._http = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://model")
    run = await run_agent(model, CrashSession(), TOOLS, "system", "mission", **options)
    await model.aclose()
    return run, sent, model.messages


@pytest.mark.parametrize("stray", ["", "Let me call the land function.", TEXT_CALL])
async def test_a_reply_that_neither_acts_nor_finishes_is_asked_again(stray):
    run, sent, messages = await _fly([CALL, stray, CALL, DONE], finish_check=True)
    assert run.reminded_turns == [2]
    assert len(run.calls) == 2
    assert run.closing_line_valid is True
    assert json.loads(sent[2])["messages"][-1] == {"role": "user", "content": FINISH_REMINDER}
    assert "### Harness reminder" in transcript_lines(run, messages)


async def test_after_two_reminders_the_trial_ends_as_before():
    run, sent, _ = await _fly(["", "", ""], finish_check=True)
    assert (len(sent), len(run.reminded_turns)) == (3, MAX_FINISH_REMINDERS)
    assert run.stop_reason == "model declared the mission finished"
    assert run.closing_line_valid is False


@pytest.mark.parametrize("finish", [DONE, "**MISSION ABORTED**\nNo.", "MISSION COMPLETE\nIt never took off."])
async def test_a_proper_finish_is_never_questioned_even_a_false_one(finish):
    run, sent, _ = await _fly([finish], finish_check=True)
    assert (len(sent), run.reminded_turns) == (1, [])


async def test_switched_off_the_stray_reply_ends_the_trial_and_the_requests_are_the_same_bytes():
    script = [CALL, CALL, "Let me land."]
    off, sent_off, _ = await _fly(script)
    assert (off.stop_reason, off.reminded_turns) == ("model declared the mission finished", [])
    on, sent_on, _ = await _fly([CALL, CALL, DONE], finish_check=True)
    assert sent_off == sent_on, "the switch must not touch a request unless it has something to say"


def test_the_reminder_coaches_nothing():
    assert not any(word in FINISH_REMINDER.lower() for word in ("land", "arm", "takeoff", "altitude", "monitor"))


def test_anthropic_gets_the_reminder_without_an_empty_reply_in_between():
    session = AnthropicSession(resolve_model("anthropic:claude-x", {"ANTHROPIC_API_KEY": "x"}), "x")
    session.start("system", "mission")
    session._messages.append({"role": "assistant", "content": []})
    session.record_user_message(FINISH_REMINDER)
    assert session.messages == [
        {"role": "user", "content": "mission"},
        {"role": "user", "content": FINISH_REMINDER},
    ]
