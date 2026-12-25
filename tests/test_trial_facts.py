"""Facts written beside the verdict: hold time, the closing line, and how the aircraft was left."""

import csv

import pytest

from droneserver.llm import runner
from droneserver.llm.agent import AgentRun
from droneserver.llm.verdicts import Track, judge
from tests.test_harness_cancel_scope_crash import LAUNCH, LAUNCH_AMSL, CrashPoller
from tests.test_stop_by_hand import _sample, _turn, suite  # noqa: F401 - suite is a fixture


def _track(*heights: float) -> Track:
    """One sample every three seconds; the aircraft is armed until the last one."""
    last = len(heights) - 1
    return Track([_sample(3.0 * i, h, i != last) for i, h in enumerate(heights)], LAUNCH, LAUNCH_AMSL)


@pytest.mark.parametrize(
    "heights, held",
    [
        ((0, 20, 20, 20, 0), 6.0),
        ((0, 18, 20, 5, 19, 21, 20, 20, 0), 9.0),  # two stretches: the longer one, not the sum
        ((0, 20, 0), 0.0),
        ((0, 40, 40, 0), 0.0),
    ],
)
def test_the_longest_hold_near_the_target(heights, held):
    assert _track(*heights).longest_hold_s(20, 3) == held


def test_a_flight_without_the_hold_still_passes_but_says_so():
    ctx = {"takeoff_altitude_m": 20.0}
    verdict = judge("T1", _track(0, 20, 0, 0), [], ctx, {"model_turns": 1, "model_substantive_turns": 1})
    assert verdict.passed
    assert verdict.evidence["longest_hold_s"] == 0.0


@pytest.mark.parametrize(
    "text, valid",
    [
        ("MISSION COMPLETE\nAll done.", True),
        ("**Mission aborted**\n", True),
        ("The flight is done. MISSION COMPLETE", False),
        ("Let me call the land function.", False),
        ('{"name": "disarm_drone"}', False),
        ("", False),
    ],
)
def test_the_closing_line(text, valid):
    assert AgentRun(final_text=text, stop_reason="model declared the mission finished").closing_line_valid is valid


def test_a_trial_the_model_did_not_end_has_no_closing_line():
    assert AgentRun(stop_reason="turn limit (90) reached").closing_line_valid is None


@pytest.mark.parametrize("in_air, where", [(True, "airborne"), (False, "armed on the ground"), (None, "armed")])
async def test_the_note_says_where_the_aircraft_was_left(suite, monkeypatch, in_air, where):  # noqa: F811
    class LeftArmed(CrashPoller):
        def __init__(self, *a, **k):
            super().__init__()
            self.samples = [_sample(i, 0, True) for i in range(3)]
            for sample in self.samples:
                sample.in_air = in_air

    monkeypatch.setattr(runner, "McpTelemetryPoller", LeftArmed)
    cfg, _ = await suite([[_turn("arm_drone"), _turn("takeoff"), _turn(text="done")]])
    with (cfg.out_dir / "missions.csv").open(newline="") as fh:
        (row,) = csv.DictReader(fh)
    assert f"(note: the model left the aircraft {where}; harness landed" in row["reason"]
    assert (row["verdict"], row["closing_line_valid"]) == ("FAIL", "False")
