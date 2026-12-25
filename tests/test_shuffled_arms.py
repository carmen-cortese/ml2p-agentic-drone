"""scripts/run_shuffled_arms.py, with a stand-in for the harness."""

import importlib.util
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from droneserver.llm.providers import AnthropicSession, OpenAICompatibleSession, ProviderError, resolve_model

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_shuffled_arms.py"

#: Writes one row, and a line about how it was called. Fails as $VERDICT and $CODE say.
STAND_IN = """
import csv, json, os, sys
from pathlib import Path
a = sys.argv
out = Path(a[a.index("--out") + 1]) / "run"
out.mkdir(parents=True, exist_ok=True)
with open(os.environ["CALLS"], "a") as fh:
    fh.write(json.dumps([a[1:], os.environ.get("LLM_FINISH_CHECK", "")]) + "\\n")
row = {"mission_id": "T1", "verdict": os.environ.get("VERDICT", "PASS"), "model_claim": "complete",
       "context_overflow_turns": "0", "mission_above_idle_energy_j": "50"}
with (out / "missions.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, list(row)); w.writeheader(); w.writerow(row)
sys.exit(int(os.environ.get("CODE", "0")))
"""


@pytest.fixture
def arms(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_shuffled_arms", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    harness = tmp_path / "harness.py"
    harness.write_text(STAND_IN)
    module.HARNESS = harness
    calls = tmp_path / "calls"
    monkeypatch.setenv("CALLS", str(calls))
    plan = {
        "out": str(tmp_path / "out"),
        "trials": 3,
        "missions": "T1",
        "seed": 10,
        "args": ["--model", "m"],
        "arms": {"a": {}, "b": {"args": ["--extra"], "env": {"LLM_FINISH_CHECK": "1"}}},
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["x", str(path), *options])
        code = module.main()
        return code, [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []

    module.plan, module.run = plan, run
    return module


def test_every_block_has_every_arm_and_the_order_is_repeatable(arms):
    plan = {**arms.plan, "trials": 40}
    slots = arms.order(plan)
    assert slots == arms.order(plan)
    blocks = [[arm for arm, block in slots if block == b] for b in range(40)]
    assert all(sorted(block) == ["a", "b"] for block in blocks)
    assert {tuple(block) for block in blocks} == {("a", "b"), ("b", "a")}


def test_it_flies_every_trial_once_with_its_own_seed_and_setup(arms, capsys):
    code, calls = arms.run()
    assert (code, len(calls)) == (0, 6)
    seeds = sorted(args[args.index("--seed") + 1] for args, _ in calls)
    assert seeds == ["10", "10", "11", "11", "12", "12"], "both arms of a block share a seed"
    assert all(("--extra" in args) == (switch == "1") for args, switch in calls)
    assert "| b | T1 | 3/3 | 0 | 0 | 0 | 0 | 50 |" in capsys.readouterr().out
    assert len(arms.run()[1]) == 6, "nothing is flown twice"


def test_a_trial_lost_to_the_equipment_stops_it_and_is_flown_again_next_time(arms, monkeypatch):
    monkeypatch.setenv("VERDICT", "LINK")
    code, calls = arms.run()
    assert (code, len(calls)) == (1, 1)
    monkeypatch.delenv("VERDICT")
    code, calls = arms.run()
    assert (code, len(calls)) == (0, 1 + 6)


def test_a_failed_mission_goes_on_to_the_next_trial(arms, monkeypatch):
    monkeypatch.setenv("VERDICT", "FAIL")
    monkeypatch.setenv("CODE", "1")
    code, calls = arms.run()
    assert (code, len(calls)) == (0, 6)


def test_a_run_the_operator_ended_stops_here_too(arms, monkeypatch):
    monkeypatch.setenv("VERDICT", "STOPPED")
    monkeypatch.setenv("CODE", "6")
    code, calls = arms.run()
    assert (code, len(calls)) == (6, 1)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_waits_for_the_harness_to_land(arms, tmp_path, number):
    """SIGTERM is passed on; Ctrl-C comes from the terminal, so here only this script gets it."""
    ready, landed = tmp_path / "ready", tmp_path / "landed"
    arms.HARNESS.write_text(
        "import signal, sys, time\nfrom pathlib import Path\n"
        "def land(*_):\n    time.sleep(0.5)\n"
        f"    Path({str(landed)!r}).touch()\n    sys.exit(6)\n"
        f"signal.signal(signal.SIGTERM, land)\nPath({str(ready)!r}).touch()\ntime.sleep(3)\nland()\n"
    )

    def send():
        while not ready.exists():
            time.sleep(0.02)
        os.kill(os.getpid(), number)

    threading.Thread(target=send, daemon=True).start()
    assert arms.run()[0] == 6
    assert landed.exists()


def test_the_summary_alone_flies_nothing(arms):
    assert arms.run("--summary") == (0, [])


def test_the_seed_is_only_sent_when_set():
    route = resolve_model("openai:gpt-5.2", {"OPENAI_API_KEY": "x"})
    assert "seed" not in OpenAICompatibleSession(route, "x")._body([])
    assert OpenAICompatibleSession(route, "x", seed=3)._body([])["seed"] == 3
    with pytest.raises(ProviderError, match="no seed"):
        AnthropicSession(resolve_model("anthropic:claude-x", {"ANTHROPIC_API_KEY": "x"}), "x", seed=3)
