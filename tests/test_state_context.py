"""LLM_STATE_CONTEXT (state_context.py): every request is rebuilt from the present.

Replays the shape of the 2026-12-22 Qwen3-4B T1 loop: arm, a long think,
takeoff refused because the drone disarmed itself. With the switch on, each
request must be just the system prompt and one fresh state message; earlier
replies and their reasoning must never be sent again.
"""

from __future__ import annotations

import asyncio
import json
import time

import httpx

from droneserver.llm.agent import AgentRun, run_agent, transcript_lines
from droneserver.llm.context_log import ContextLog
from droneserver.llm.hooks import state_context_enabled
from droneserver.llm.mcp_session import CallRecord, McpTelemetryPoller, TelemetrySample
from droneserver.llm.providers import OpenAICompatibleSession, ToolSpec, resolve_model
from droneserver.llm.runner import _log_harness_changes
from droneserver.llm.state_context import StateContext, render_message

TOOLS = [
    ToolSpec(name=n, description=n, parameters={"type": "object", "properties": {}})
    for n in ("get_armed", "arm_drone", "takeoff")
]
LAUNCH = (-35.363262, 149.165237)
SECRET_THOUGHT = "I think the arm needs a confirm token"


def _sample(t: float, armed: bool | None, in_air: bool | None = False, alt: float | None = 0.0) -> TelemetrySample:
    return TelemetrySample(
        t=t,
        latitude_deg=LAUNCH[0],
        longitude_deg=LAUNCH[1],
        relative_altitude_m=alt,
        armed=armed,
        in_air=in_air,
    )


def _record(turn, tool, args, status, started, result=None, rule=None, error=None) -> CallRecord:
    return CallRecord(
        turn=turn,
        seq=1,
        tool=tool,
        arguments=args,
        started_at=started,
        wall_ms=1.0,
        status=status,
        rule=rule,
        error=error,
        result=result or {},
    )


# -- the message itself ------------------------------------------------------------


def test_message_has_mission_fresh_state_actions_and_refusal_reason():
    t0 = 1_000_000.0
    run = AgentRun(started_at=t0)
    run.calls = [
        _record(1, "get_armed", {}, "success", t0 + 5, {"status": "success", "armed": False}),
        _record(2, "arm_drone", {"force": False}, "success", t0 + 200, {"status": "success", "armed": True}),
        _record(
            3,
            "takeoff",
            {"takeoff_altitude": 20},
            "rejected",
            t0 + 303,
            rule="precondition.takeoff_requires_armed",
            error="takeoff was commanded while the drone is disarmed",
        ),
    ]
    text = render_message("Fly to 20 m.", _sample(t0 + 310, armed=False), run, t0 + 311, t0, LAUNCH)

    assert text.startswith(
        "MISSION (from the operator, given at T+00:00; it is repeated here every turn):\nFly to 20 m."
    )
    assert "CURRENT DRONE STATE (read 1.0 s ago, at T+05:10):" in text
    assert "- armed: no (for 1 s)" in text and "- in the air: no (for 1 s)" in text
    assert "- height above home: 0.0 m (within 1 m of this height for 1 s)" in text
    assert "(0.0 m north and 0.0 m east of the launch point)" in text
    assert "1. T+00:05 get_armed() -> success:" in text
    assert "2. T+03:20 arm_drone(force=false) -> success:" in text
    assert (
        "3. T+05:03 takeoff(takeoff_altitude=20) -> REFUSED [precondition.takeoff_requires_armed]: "
        "takeoff was commanded while the drone is disarmed"
    ) in text
    assert "NOW: T+05:11. Last call: takeoff(takeoff_altitude=20) at T+05:03, 8 s ago." in text


def test_order_keeps_the_growing_part_first_for_the_prompt_cache():
    """Mission and action log first: the next turn's message starts with this one's log."""
    t0 = 0.0
    run = AgentRun()
    run.calls = [_record(1, "arm_drone", {}, "success", 5, {"status": "success", "armed": True})]
    first = render_message("m", _sample(8, armed=True), run, 9, t0)
    run.calls.append(_record(2, "takeoff", {"takeoff_altitude": 20}, "success", 12, {"status": "success"}))
    second = render_message("m", _sample(30, armed=True, in_air=True, alt=20), run, 31, t0)
    assert second.startswith(first.split("\n\nLATEST RESULT")[0] + "\n2. T+00:12 takeoff(")
    assert second.index("ACTIONS SO FAR") < second.index("LATEST RESULT") < second.index("CURRENT DRONE STATE")
    assert second.rstrip().splitlines()[-1].startswith("NOW: T+00:31.")


def test_how_long_figures_come_from_the_recorder_samples():
    """The 2026-12-22 hover: at 20 m since T+01:20, a hold at T+01:33, now T+05:30."""
    t0 = 0.0
    history = [
        _sample(60, armed=True, in_air=False, alt=0.0),
        _sample(70, armed=None, in_air=None, alt=12.0),  # a position-only sample
        _sample(76, armed=True, in_air=True, alt=19.6),
        _sample(80, armed=None, in_air=None, alt=19.9),
        _sample(200, armed=True, in_air=True, alt=20.1),
    ]
    run = AgentRun()
    run.calls = [
        _record(4, "hold_position", {}, "success", 93, {"status": "success"}),
        _record(5, "get_landed_state", {}, "success", 120, {"status": "success", "landed_state": "IN_AIR"}),
    ]
    now = 330.0
    text = render_message("m", _sample(329, armed=True, in_air=True, alt=20.0), run, now, t0, LAUNCH, history)
    assert "- armed: yes (for 4 min 30 s)" in text  # since the 60 s sample
    assert "- in the air: yes (for 4 min 14 s)" in text  # since 76 s
    assert "- height above home: 20.0 m (within 1 m of this height for 4 min 14 s)" in text
    assert "within 2 m of here for 4 min 30 s" in text
    assert (
        "NOW: T+05:30. Last call: get_landed_state() at T+02:00, 3 min 30 s ago. "
        "Last command that was not a get_ query: hold_position() at T+01:33, 3 min 57 s ago."
    ) in text


def test_only_the_latest_result_is_kept_whole():
    t0 = 0.0
    big = {"status": "success", "blob": "x" * 1500}
    run = AgentRun()
    run.calls = [_record(1, "get_armed", {}, "success", 1, big), _record(2, "get_armed", {}, "success", 2, big)]
    lines = render_message("m", None, run, 3, t0).splitlines()
    logged = [line for line in lines if line.startswith(("1. ", "2. "))]
    assert all(len(line) < 400 for line in logged)  # every log line is cut, so it never changes
    latest = lines[lines.index("LATEST RESULT, in full (get_armed):") + 1]
    assert len(latest) > 1500  # the latest is also shown whole


def test_unreadable_state_is_said_plainly():
    text = render_message("m", None, AgentRun(), 10, 0)
    assert "CURRENT DRONE STATE: unavailable" in text
    assert "ACTIONS SO FAR: none yet." in text


def test_unknown_values_are_unknown_not_false():
    text = render_message("m", _sample(5, armed=None, in_air=None, alt=None), AgentRun(), 5, 0)
    assert "- armed: unknown" in text and "- in the air: unknown" in text
    assert "- height above home: unknown" in text


# -- the agent loop --------------------------------------------------------------


def _reply(message: dict) -> dict:
    return {
        "choices": [{"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _call(i: int, name: str, args: str = "{}") -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}


class RefusingServer:
    """Arms, then refuses takeoff as disarmed: the drone disarmed itself meanwhile."""

    async def call(self, name, arguments, turn, seq, timeout_s):
        if name == "takeoff":
            record = _record(
                turn,
                name,
                arguments,
                "rejected",
                time.time(),
                rule="precondition.takeoff_requires_armed",
                error="takeoff was commanded while the drone is disarmed",
            )
            return {"status": "rejected", "error": record.error}, record
        result = {"status": "success", "armed": name == "arm_drone"}
        return result, _record(turn, name, arguments, "success", time.time(), result)


def _session(replies: list[dict], seen: list[dict]) -> OpenAICompatibleSession:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=replies.pop(0))

    session = OpenAICompatibleSession(resolve_model("ollama:qwen3:4b", env={"OLLAMA_API_KEY": "unused"}), "test")
    session._http = httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(handler))
    return session


def _fly(tmp_path=None):
    replies = [
        _reply(
            {"role": "assistant", "content": "", "reasoning": SECRET_THOUGHT, "tool_calls": [_call(1, "arm_drone")]}
        ),
        _reply({"role": "assistant", "content": "Armed; taking off.", "tool_calls": [_call(2, "takeoff")]}),
        _reply({"role": "assistant", "content": "MISSION ABORTED: it keeps disarming."}),
    ]
    seen: list[dict] = []
    reads = [_sample(time.time(), armed=False), _sample(time.time(), armed=True), _sample(time.time(), armed=False)]

    async def read_state():
        return reads.pop(0)

    state = StateContext(mission="Take off to 20 m.", read_state=read_state, launch=LAUNCH)
    log = ContextLog(tmp_path, "T1_t1") if tmp_path is not None else None
    run = asyncio.run(
        run_agent(
            _session(replies, seen),
            RefusingServer(),
            TOOLS,
            "SYSTEM PROMPT",
            "Take off to 20 m.",
            state_context=state,
            on_context=log.record if log else None,
        )
    )
    return run, seen, log


def test_every_request_is_the_system_prompt_plus_one_fresh_state_message():
    run, seen, _ = _fly()
    assert run.stop_reason == "model declared the mission finished"
    assert len(seen) == 3
    for request in seen:
        roles = [m["role"] for m in request["messages"]]
        assert roles == ["system", "user"]
        assert request["messages"][0]["content"] == "SYSTEM PROMPT"
        # The tools are still offered every turn.
        assert [t["function"]["name"] for t in request["tools"]] == ["get_armed", "arm_drone", "takeoff"]

    first, second, third = (r["messages"][1]["content"] for r in seen)
    assert "ACTIONS SO FAR: none yet." in first and "- armed: no" in first
    assert "arm_drone() -> success" in second and "- armed: yes" in second
    assert "REFUSED [precondition.takeoff_requires_armed]" in third and "- armed: no" in third
    # The model's visible note is carried forward; its reasoning never is.
    assert "YOUR LAST NOTE:\nArmed; taking off." in third
    for request in seen[1:]:
        assert SECRET_THOUGHT not in json.dumps(request)


def test_transcript_keeps_the_whole_conversation():
    run, _, _ = _fly()
    roles = [m["role"] for m in run.conversation]
    assert roles == ["user", "assistant", "tool", "user", "assistant", "tool", "user", "assistant"]
    text = transcript_lines(run, [{"role": "system", "content": "SYSTEM PROMPT"}, *run.conversation])
    assert text.count("### Operator request") == 1
    assert text.count("### State message sent to the model") == 2


def test_context_log_shows_each_state_message_as_new(tmp_path):
    _, _, log = _fly(tmp_path)
    md = log.md_path.read_text(encoding="utf-8")
    assert md.count("## Turn") == 3
    assert md.count("**[1] user**") == 3  # the state message, every turn
    assert md.count("**[0] system**") == 1  # the unchanged system prompt, once
    assert "1 message(s) from the previous request are not in this one" in md


def test_without_the_switch_the_history_grows_as_before():
    replies = [
        _reply({"role": "assistant", "content": "", "tool_calls": [_call(1, "arm_drone")]}),
        _reply({"role": "assistant", "content": "MISSION COMPLETE"}),
    ]
    seen: list[dict] = []
    run = asyncio.run(run_agent(_session(replies, seen), RefusingServer(), TOOLS, "sys", "fly"))
    assert [len(r["messages"]) for r in seen] == [2, 4]
    assert run.conversation == []


# -- the switch and the fresh reading --------------------------------------------


def test_env_switch_and_disclosure(monkeypatch):
    assert not state_context_enabled()
    monkeypatch.setenv("LLM_STATE_CONTEXT", "1")
    assert state_context_enabled()
    lines: list[str] = []
    _log_harness_changes(lines.append, [], False, False, False, True)
    assert any("LLM_STATE_CONTEXT ON" in line and "disclosed change" in line for line in lines)


class FakeTelemetrySession:
    def __init__(self):
        self.calls: list[str] = []

    async def __aenter__(self):
        return self

    async def aclose(self):
        pass

    async def call_raw(self, tool, args, timeout):
        self.calls.append(tool)
        if tool == "get_position":
            return {"status": "success", "position": {"relative_altitude_m": 1.5}}
        if tool == "get_armed":
            return {"status": "success", "armed": True}
        return {"status": "success", "in_air": False}


def test_fresh_state_takes_a_full_reading_now_not_at_the_next_poll():
    async def scenario():
        poller = McpTelemetryPoller("http://unused", interval_s=60.0)  # next poll a minute away
        poller.session = FakeTelemetrySession()
        await poller.start()
        await asyncio.sleep(0.05)  # let the first cycle run
        before = time.time()
        sample = await poller.fresh_state(timeout_s=5)
        took = time.time() - before
        await poller.stop()
        return sample, took, poller.session.calls

    sample, took, calls = asyncio.run(scenario())
    assert sample is not None and sample.armed is True and sample.relative_altitude_m == 1.5
    assert took < 2.0
    assert calls.count("get_armed") >= 2  # the first cycle, then the requested one


def test_fresh_state_is_none_when_the_poller_is_not_running():
    poller = McpTelemetryPoller("http://unused")
    assert asyncio.run(poller.fresh_state(timeout_s=1)) is None


def test_repeated_mission_says_when_and_where_it_was_given():
    """The 2026-12-23 T2 overshoot: "60 m north of where it is standing now", re-read each turn."""
    from droneserver.llm.verdicts import offset

    mission = "Fly the drone to a point 60 metres due north of where it is standing now."
    origin = _sample(0.5, armed=False)
    north_60 = offset(LAUNCH[0], LAUNCH[1], 60.0, 0.0)
    here = TelemetrySample(
        t=100, latitude_deg=north_60[0], longitude_deg=north_60[1], relative_altitude_m=20.0, armed=True, in_air=True
    )
    text = render_message(mission, here, AgentRun(), 101, 0, LAUNCH, [], origin)
    heading = text.splitlines()[0]
    assert heading.startswith(
        "MISSION (from the operator, given at T+00:00, when the drone was at the launch point on the ground."
    )
    assert '"now" or "here" in it refer to that moment and place' in heading
    assert text.splitlines()[1] == mission  # the operator's words are unchanged
    # offset() and distance_m() differ by ~0.1 m over 60 m; either reading is right.
    assert "(59.9 m north and 0.0 m east of the launch point)" in text or (
        "(60.0 m north and 0.0 m east of the launch point)" in text
    )


def test_mission_heading_is_the_same_every_turn_so_it_stays_cached():
    origin = _sample(0.5, armed=False)
    a = render_message("m", _sample(10, armed=True), AgentRun(), 11, 0, LAUNCH, [], origin)
    b = render_message("m", _sample(50, armed=True, in_air=True, alt=20), AgentRun(), 51, 0, LAUNCH, [], origin)
    assert a.splitlines()[0] == b.splitlines()[0]


def test_offsets_read_south_and_west_too():
    from droneserver.llm.state_context import _offset_words
    from droneserver.llm.verdicts import offset

    p = offset(LAUNCH[0], LAUNCH[1], -30.0, -40.0)
    assert _offset_words(LAUNCH, p) == "30.0 m south and 40.0 m west"


def test_state_context_remembers_the_first_reading_as_the_mission_origin():
    reads = [_sample(1, armed=False), _sample(2, armed=True, in_air=True, alt=15.0)]

    async def read_state():
        return reads.pop(0)

    state = StateContext(mission="m", read_state=read_state, launch=LAUNCH, started_at=0)
    first = asyncio.run(state.render(AgentRun()))
    second = asyncio.run(state.render(AgentRun()))
    assert "at the launch point on the ground" in first.splitlines()[0]
    assert first.splitlines()[0] == second.splitlines()[0]
