"""run.json: what it says, and what must never be in it."""

import getpass
import json
import subprocess
from pathlib import Path

import pytest

from droneserver.llm import run_record
from droneserver.llm.mcp_session import CallRecord
from droneserver.llm.providers import resolve_model
from droneserver.llm.runner import SuiteConfig
from tests.test_energy_in_a_run import SCRIPT
from tests.test_stop_by_hand import suite  # noqa: F401 - a fixture


def _record(cfg) -> dict:
    return json.loads((cfg.out_dir / "run.json").read_text())


async def test_a_run_says_how_it_was_set_up(suite, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LLM_STEP_PROMPT", "1")
    cfg, _ = await suite([SCRIPT], model_options={"temperature": 0.6})
    record = _record(cfg)
    assert record["model"]["name"] == "gpt-5.2"
    assert record["model"]["options"]["temperature"] == 0.6
    assert record["model"]["options"]["reasoning_effort"] is None, "not set by us is recorded as unknown"
    assert record["harness_switches"]["LLM_STEP_PROMPT"] is True
    assert record["harness_switches"]["LLM_ONE_CALL_PER_TURN"] is False
    assert record["tools_shown"] == ["takeoff"]
    assert record["energy_measured"] is False
    assert set(record["drone_server"].values()) == {None}, "nothing the server did not say"
    assert len(record["code"]["commit"]) == 40


def test_no_secret_path_url_or_user_name_gets_in(monkeypatch, tmp_path):
    planted = "PLANTED-SECRET"
    for name in ("OPENAI_API_KEY", "OLLAMA_API_KEY", "SAFETY_API_KEYS", "LLM_TOOL_ALLOWLIST", "LLM_STEP_PROMPT"):
        monkeypatch.setenv(name, planted)
    config = SuiteConfig(
        url=f"http://{planted}",
        api_key=planted,
        recorder_api_key=planted,
        model_spec=f"openai:{planted}",
        missions=["T1"],
        out_dir=tmp_path,
        maps_url=planted,
        maps_api_key=planted,
        key_id=planted,
        target_label=planted,
        link_recovery_command=planted,
        audit_log=tmp_path / planted,
        model_options={"api_key": planted},
    )
    run_record.RunRecord(config, resolve_model("gpt-5.2"), "2026-01-01", print).save()
    text = (tmp_path / "run.json").read_text()
    for private in (planted, str(Path.home()), str(tmp_path), getpass.getuser()):
        assert private not in text


def _land(result) -> CallRecord:
    return CallRecord(
        turn=1, seq=1, tool="land", arguments={}, started_at=0.0, wall_ms=1.0, status="success", result=result
    )


@pytest.mark.parametrize(
    "result, waited",
    [
        ({"status": "success", "touched_down": True}, True),
        ({"status": "in_progress", "touched_down": False}, True),
        ({"status": "success", "message": "Landing initiated"}, False),
        ({"status": "rejected"}, None),
        (None, None),
    ],
)
def test_whether_land_waited_is_read_off_its_reply(result, waited):
    assert run_record.land_waited([_land(result)]) is waited


def test_the_power_mode_is_read_on_a_jetson_and_unknown_elsewhere(monkeypatch):
    monkeypatch.setattr(run_record, "_output_of", lambda *command: "NV Power Mode: 15W\n0")
    assert run_record._machine()["jetson_power_mode"] == "15W"
    monkeypatch.setattr(run_record, "_output_of", lambda *command: None)
    assert run_record._machine()["jetson_power_mode"] is None


def test_a_command_that_is_missing_or_hangs_is_only_unknown(monkeypatch):
    assert run_record._output_of("no-such-command-here") is None

    def hang(*a, **k):
        raise subprocess.TimeoutExpired("x", 10)

    monkeypatch.setattr(subprocess, "run", hang)
    assert run_record._output_of("git") is None


async def test_the_servers_own_switch_is_read_off_the_audit_log(suite, tmp_path):  # noqa: F811
    audit = tmp_path / "audit.jsonl"
    audit.write_text(json.dumps({"ts": "2999-01-01T00:00:00+00:00", "guards": {"airborne_reason_first": True}}) + "\n")
    cfg, _ = await suite([SCRIPT], audit_log=audit)
    assert _record(cfg)["drone_server"]["airborne_reason_first"] is True
