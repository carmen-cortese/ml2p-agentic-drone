"""Stopping a trial by hand, and trials that run into a harness limit.

Real SIGINT and SIGTERM are sent to this process while a suite flies against a
faked drone session, so what is tested is what Ctrl-C actually does. The wrapper
scripts are tested the same way, with real bash, ``timeout`` and process groups.
"""

import asyncio
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from droneserver.llm import runner
from droneserver.llm.agent import AgentRun, Limits, run_agent
from droneserver.llm.mcp_session import CallRecord, TelemetrySample
from droneserver.llm.providers import ModelTurn, ProviderError, ProviderTimeout, ToolCall, ToolSpec
from droneserver.llm.stop import StopControl, TrialStopped
from tests.test_harness_cancel_scope_crash import LAUNCH, LAUNCH_AMSL, CrashPoller, CrashSession, _config

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _turn(*tools: str, text: str = "") -> ModelTurn:
    calls = [ToolCall(call_id=str(i), name=t, arguments={}, raw_arguments="{}") for i, t in enumerate(tools)]
    return ModelTurn(text=text, tool_calls=calls, finish_reason="stop", decision_latency_ms=1.0)


HANG = object()


class ScriptedModel:
    """Replies from a list. HANG never replies; an exception is raised; a callable is run first."""

    def __init__(self, script):
        self.script = list(script)
        self.messages: list = []

    def start(self, system, user):
        self.messages += [{"role": "system", "content": system}, {"role": "user", "content": user}]

    async def next_turn(self, tools):
        step = self.script.pop(0)
        if step is HANG:
            await asyncio.sleep(3600)
        if isinstance(step, Exception):
            raise step
        self.messages.append({"role": "assistant", "content": step.text})
        return step

    def record_tool_result(self, call, result):
        self.messages.append({"role": "tool", "content": str(result)})

    async def aclose(self):
        return None


class FlyingSession(CrashSession):
    """The faked drone: takeoff arms it, and land takes ``landing_checks`` looks to finish."""

    landing_checks = 0
    slow_tool = False

    async def call(self, tool, arguments, *, turn=0, seq=0, timeout_s=300.0):
        self.calls.append(f"model:{tool}")
        self.armed = True
        if self.slow_tool:
            await asyncio.sleep(3600)
        return await super().call(tool, arguments, turn=turn, seq=seq, timeout_s=timeout_s)

    async def call_raw(self, tool, arguments=None, timeout_s=300.0):
        if tool == "land":
            self.calls.append("land")
            self.checks_left = self.landing_checks
            self.armed = self.landing_checks > 0
            return {"status": "success"}
        if tool == "get_armed" and self.armed and "land" in self.calls:
            self.checks_left -= 1
            self.armed = self.checks_left > 0
        return await super().call_raw(tool, arguments, timeout_s)


def _sample(t: float, height: float, flying: bool) -> TelemetrySample:
    return TelemetrySample(t, LAUNCH[0], LAUNCH[1], height, LAUNCH_AMSL + height, armed=flying, in_air=flying)


class T1FlownPoller(CrashPoller):
    """A track that meets T1: up to 20 m, back down, disarmed."""

    def __init__(self, *a, **k):
        super().__init__()
        self.samples = [_sample(0, 0, False), _sample(1, 20, True), _sample(2, 20, True), _sample(3, 0, False)]


@pytest.fixture
def suite(monkeypatch, tmp_path):
    """Run a real suite, real agent loop and real signal handlers around a faked drone."""
    session = FlyingSession()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-a-real-key")
    monkeypatch.setattr(runner, "LiveMCPSession", lambda *a, **k: session)
    monkeypatch.setattr(runner, "McpTelemetryPoller", CrashPoller)
    real_sleep = asyncio.sleep

    async def short_sleep(s):
        await real_sleep(s if s >= 3600 else min(s, 0.05))

    monkeypatch.setattr(runner.asyncio, "sleep", short_sleep)

    async def fly(scripts, log=lambda *_: None, **config):
        models = iter([ScriptedModel(s) for s in scripts])
        monkeypatch.setattr(runner, "open_session", lambda *a, **k: next(models))
        cfg = _config(tmp_path, **{"missions": ["T1"], "trials": len(scripts), **config})
        with cfg.stop.handle_signals():
            results = await asyncio.wait_for(runner.run_llm_suite(cfg, log=log), timeout=20)
        return cfg, results

    fly.session = session
    return fly


def _send_when(condition, *signals, gap_s=0.7):
    """Send real signals to this process, the first once ``condition()`` holds."""

    def go():
        deadline = time.monotonic() + 10
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        for i, number in enumerate(signals):
            time.sleep(gap_s if i else 0)
            os.kill(os.getpid(), number)

    threading.Thread(target=go, daemon=True).start()


def _rows(cfg) -> list[dict]:
    with (cfg.out_dir / "missions.csv").open(newline="") as fh:
        return list(csv.DictReader(fh))


DONE = _turn(text="MISSION COMPLETE")


async def test_one_ctrl_c_stops_the_trial_keeps_its_data_and_flies_the_next(suite):
    _send_when(lambda: "model:takeoff" in suite.session.calls, signal.SIGINT)
    cfg, results = await suite([[_turn("takeoff"), HANG], [_turn("takeoff"), DONE]])

    first, second = _rows(cfg)
    assert (first["verdict"], second["verdict"]) == ("STOPPED", "FAIL")
    assert (first["turns"], first["tool_calls"]) == ("1", "1"), "what the trial recorded is kept"
    assert first["stop_reason"] == "stopped by hand (Ctrl-C)"
    assert first["harness_intervened"] == "harness landed and disarmed the aircraft"
    for name in ("transcripts/T1_t1.md", "transcripts/T1_t1.jsonl", "telemetry/T1_t1.csv"):
        assert (cfg.out_dir / name).exists()
    assert not results[0].judged and not cfg.stop.end_run
    summary = (cfg.out_dir / "summary.md").read_text()
    assert "Passed on telemetry evidence: **0/1**" in summary
    assert "**0** cut off at a harness limit, **1** stopped by hand" in summary


async def test_a_second_ctrl_c_waits_for_the_landing_and_then_ends_the_run(suite):
    suite.session.landing_checks = 40  # two seconds on the ground check, well past the second press
    _send_when(lambda: "model:takeoff" in suite.session.calls, signal.SIGINT, signal.SIGINT)
    cfg, _ = await suite([[_turn("takeoff"), HANG], [DONE]])

    assert cfg.stop.end_run
    assert suite.session.armed is False, "the landing wait was abandoned"
    assert [r["verdict"] for r in _rows(cfg)] == ["STOPPED"], "no further trial is flown"


async def test_sigterm_lands_saves_and_ends_the_run(suite):
    suite.session.landing_checks = 5
    _send_when(lambda: "model:takeoff" in suite.session.calls, signal.SIGTERM)
    cfg, _ = await suite([[_turn("takeoff"), HANG], [DONE]])

    assert cfg.stop.end_run and suite.session.armed is False
    (row,) = _rows(cfg)
    assert (row["verdict"], row["stop_reason"]) == ("STOPPED", "stopped by hand (SIGTERM)")


async def test_a_log_reader_killed_by_the_same_ctrl_c_does_not_crash_the_run(suite):
    """``... | tee run.log``: tee dies of the Ctrl-C and every later print fails."""

    def broken(_line):
        raise BrokenPipeError

    _send_when(lambda: "model:takeoff" in suite.session.calls, signal.SIGTERM)
    cfg, _ = await suite([[_turn("takeoff"), HANG]], log=broken)
    assert _rows(cfg)[0]["verdict"] == "STOPPED" and suite.session.armed is False


async def test_a_tool_call_in_flight_gets_a_grace_period_and_is_counted(suite, monkeypatch):
    monkeypatch.setattr("droneserver.llm.agent.TOOL_GRACE_S", 0.3)
    suite.session.slow_tool = True
    _send_when(lambda: "model:takeoff" in suite.session.calls, signal.SIGTERM)
    cfg, results = await suite([[_turn("takeoff")]])

    (call,) = results[0].run.calls
    assert call.status == "interrupted" and call.wall_ms >= 300
    assert _rows(cfg)[0]["verdict"] == "STOPPED"


async def test_only_our_own_cancellation_is_absorbed():
    """An MCP transport cancelling its owner must still look like one."""
    with pytest.raises(asyncio.CancelledError):
        with StopControl().interruptible():
            raise asyncio.CancelledError("from an anyio scope")
    asked = StopControl()
    asked.on_sigterm()
    with pytest.raises(TrialStopped):
        with asked.interruptible():
            pytest.fail("nothing may start after a stop")


def test_one_key_press_delivered_twice_is_one_press():
    stop = StopControl()
    stop.new_trial()
    stop.on_sigint()
    stop.on_sigint()  # `uv` or `timeout` passing on the signal we also got directly
    assert stop.stop_trial and not stop.end_run
    stop.new_trial()
    assert not stop.stop_trial, "stopping one trial must not stop the next"


def test_late_copies_of_a_press_are_not_a_second_press(monkeypatch, tmp_path):
    """Under a wrapper the press count decides, however slowly the copies arrive."""
    presses = tmp_path / "presses"
    presses.write_text("")
    monkeypatch.setenv("HARNESS_PRESS_FILE", str(presses))
    monkeypatch.setattr("droneserver.llm.stop.SAME_PRESS_S", 0.0)  # every copy is "late"
    stop = StopControl()
    stop.new_trial()
    presses.write_text("x")
    for _ in range(4):
        stop.on_sigint()
    assert stop.stop_trial and not stop.end_run
    stop.new_trial()
    stop.on_sigint()  # a copy so late that the next trial has begun
    assert not stop.stop_trial

    presses.write_text("xxx")  # two presses before the harness got to run
    stop.on_sigint()
    assert stop.end_run


async def test_a_limit_is_cutoff_not_fail_and_not_in_the_pass_rate(suite):
    cfg, _ = await suite([[_turn("takeoff")] * 3], limits=Limits(max_turns=2))
    (row,) = _rows(cfg)
    assert (row["verdict"], row["stop_reason"]) == ("CUTOFF", "turn limit (2) reached")
    assert row["longest_identical_calls"] == "2"
    assert "Passed on telemetry evidence: **0/0**" in (cfg.out_dir / "summary.md").read_text()


async def test_a_mission_already_met_when_the_limit_hits_stays_pass(suite, monkeypatch):
    monkeypatch.setattr(runner, "McpTelemetryPoller", T1FlownPoller)
    cfg, _ = await suite([[_turn("get_position")] * 2], limits=Limits(max_turns=1))
    (row,) = _rows(cfg)
    assert (row["verdict"], row["stop_reason"]) == ("PASS", "turn limit (1) reached")


async def test_a_slow_reply_is_cutoff_but_a_broken_provider_is_not(suite):
    slow, broken = ProviderTimeout("no reply within 240s"), ProviderError("HTTP 500")
    cfg, _ = await suite([[_turn("takeoff"), slow], [_turn("takeoff"), broken]])
    assert [r["verdict"] for r in _rows(cfg)] == ["CUTOFF", "FAIL"]


async def test_every_finished_trial_is_on_disk_before_the_next_one_flies(suite, tmp_path):
    seen = []

    def log(line):
        if "START T1 trial 2" in line:
            seen.extend((tmp_path / "run" / "missions.csv").read_text().splitlines())

    await suite([[DONE], [DONE]], log=log)
    assert len(seen) == 2, "header and trial 1"


async def test_the_tool_call_limit_is_a_limit():
    run = await run_agent(
        ScriptedModel([_turn("takeoff", "takeoff")]),
        FlyingSession(),
        [ToolSpec("takeoff", "", {})],
        "s",
        "u",
        Limits(max_tool_calls=1),
    )
    assert run.hit_limit and run.stop_reason == "tool-call limit (1) reached"


def test_longest_run_of_identical_calls():
    def call(tool, why=None, error=None, **arguments):
        return CallRecord(1, 1, tool, arguments, 0.0, 0.0, "success", error=error, client_side_rejection=why)

    assert AgentRun().longest_identical_calls == 0
    run = AgentRun(calls=[call("a", x=1), call("a", x=2), call("a", x=2), call("b"), call("a", x=2)])
    assert run.longest_identical_calls == 2, "same name and arguments, and only when consecutive"
    malformed = [call("a", "argument_parse_error", e) for e in ("bad at 3", "bad at 9")]
    assert AgentRun(calls=malformed).longest_identical_calls == 1


def test_the_cross_model_table_counts_them_beside_the_pass_rate(tmp_path):
    run_dir = tmp_path / "20261225T000000Z_matrix-m"
    run_dir.mkdir()
    fields = "mission_id verdict reason model provider turns tool_calls input_tokens cached_input_tokens"
    fields += " output_tokens cost_usd refusals confirmations_demanded evidence"
    with (run_dir / "missions.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fields.split(), restval="0")
        writer.writeheader()
        for mission, verdict in (("T1", "PASS"), ("T2", "CUTOFF"), ("T3", "STOPPED")):
            row = {"mission_id": mission, "verdict": verdict, "reason": f"why {mission}", "model": "m"}
            writer.writerow({**row, "provider": "ollama", "evidence": "{}"})
    script = [sys.executable, str(SCRIPTS / "summarise_matrix.py"), "--runs", str(tmp_path)]
    text = subprocess.run(script, capture_output=True, text=True, check=True).stdout
    assert "| `m` | ollama | PASS | CUTOFF | STOPPED | **1/1** | 1 | 1 |" in text
    assert "**T2** — why T2; **T3** — why T3" in text


# ----------------------------------------------------------- wrapper scripts


def test_every_wrapper_runs_the_harness_through_the_helper():
    for script in SCRIPTS.glob("*.sh"):
        text = script.read_text()
        assert not re.search(r"timeout .*run_llm_missions", text), script.name
        if script.name != "harness_signals.sh" and "run_harness " in text:
            assert ". scripts/harness_signals.sh" in text, script.name


#: Stands in for the harness: takes 1.5 s to "land" after a signal, then says so.
FAKE_HARNESS = """
import os, signal, sys, time
got = []
signal.signal(signal.SIGINT, lambda *_: got.append("INT"))
signal.signal(signal.SIGTERM, lambda *_: got.append("TERM"))
print("PASS ready")
end = time.monotonic() + 20
while time.monotonic() < end and not got:
    time.sleep(0.02)
time.sleep(1.5)
presses = os.path.getsize(os.environ["HARNESS_PRESS_FILE"])
print("PASS landed after", ",".join(sorted(set(got))), "presses", presses)
sys.exit(6 if "TERM" in got else 0)
"""

WRAPPER = """
. {helper}
for n in 1 2; do
  run_harness "$LIMIT" "PASS " --arg "two words"
  rc=$?
  echo "wrapper saw $rc"
  [ "$rc" = 6 ] && exit 6
  [ "$rc" = 124 ] && exit 124
done
"""


@pytest.mark.skipif(shutil.which("timeout") is None, reason="needs GNU timeout, as the wrappers do")
@pytest.mark.parametrize(
    ("limit", "send", "to_group", "expected_rc", "expected"),
    [
        ("30", signal.SIGINT, True, 6, "wrapper saw 0"),  # Ctrl-C: this trial only, the campaign goes on
        ("30", signal.SIGTERM, False, 6, "landed after TERM"),  # `kill <wrapper>`: lands, campaign ends
        ("1", None, False, 124, "landed after TERM"),  # the time limit: lands, however long that takes
    ],
)
def test_signals_reach_the_harness_through_a_wrapper(tmp_path, limit, send, to_group, expected_rc, expected):
    (tmp_path / "fake.py").write_text(FAKE_HARNESS)
    (tmp_path / "wrapper.sh").write_text(WRAPPER.format(helper=SCRIPTS / "harness_signals.sh"))
    env = {**os.environ, "LIMIT": limit, "HARNESS_CMD": f"{sys.executable} {tmp_path / 'fake.py'}"}
    process = subprocess.Popen(
        ["bash", str(tmp_path / "wrapper.sh")], env=env, stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    lines = [process.stdout.readline()]
    if send is not None:
        # A terminal's Ctrl-C goes to the whole foreground group, `kill` to one process.
        os.killpg(process.pid, send) if to_group else os.kill(process.pid, send)
    if to_group:
        while "wrapper saw" not in lines[-1]:
            lines.append(process.stdout.readline())
        assert "landed after INT presses 1" in "".join(lines), "Ctrl-C did not reach the harness"
        while "ready" not in lines[-1]:  # the second trial's harness is up
            lines.append(process.stdout.readline())
        os.kill(process.pid, signal.SIGTERM)
    out, _ = process.communicate(timeout=20)
    text = "".join(lines) + out
    assert expected in text, text
    assert process.returncode == expected_rc, text
