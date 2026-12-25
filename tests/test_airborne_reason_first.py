"""``SAFETY_AIRBORNE_REASON_FIRST`` may change why a command is refused, never whether."""

import itertools

import pytest

from droneserver.safety import middleware
from droneserver.safety.config import SafetySettings
from droneserver.safety.tiers import TOOL_TIERS

HOME = (-35.363262, 149.165237)
GROUND_AMSL = 584.0


def _state(armed, in_air, height, unknown=False) -> dict:
    return {
        "armed": armed,
        "in_air": in_air,
        "unknown": unknown,
        "home": HOME,
        "home_altitude_m": GROUND_AMSL,
        "session_launch_amsl_m": GROUND_AMSL,
        "position": {
            "latitude_deg": HOME[0],
            "longitude_deg": HOME[1],
            "absolute_altitude_m": GROUND_AMSL + height,
            "relative_altitude_m": height,
        },
        "seconds_since_takeoff": 60.0 if in_air else None,
        "mission_uploaded": False,
    }


STATES = {
    "parked": _state(False, False, -0.02),
    "armed on the ground": _state(True, False, -0.02),
    "flying": _state(True, True, 20.0),
    "unknown": _state(False, False, 0.0, unknown=True),
}
#: Every altitude argument any tool takes, at once: each tool reads its own.
ARGUMENTS = [
    {
        "north_m": north,
        "east_m": 0.0,
        "down_m": -up,
        "latitude_deg": HOME[0] + north / 111320,
        "longitude_deg": HOME[1],
        "absolute_altitude_m": GROUND_AMSL + up,
        "altitude_m": GROUND_AMSL + up,
        "takeoff_altitude": up,
        "takeoff_altitude_m": up,
        "action": "start",
    }
    for north, up in itertools.product((0.0, 60.0, 1500.0, 9000.0), (-30.0, -1.0, 0.0, 10.0, 500.0))
]


async def _refusal(monkeypatch, tool, args, state, switch) -> dict | None:
    async def refresh(*a, **k):
        return state

    monkeypatch.setattr(middleware.LAYER.state_tracker, "refresh", refresh)
    monkeypatch.setattr(middleware.LAYER.state_tracker.state, "snapshot", lambda: state)
    settings = SafetySettings(
        _env_file=None,
        auth_enabled=False,
        tiers_enabled=False,
        rate_limit_enabled=False,
        airborne_reason_first=switch,
    )
    refusal, *_ = await middleware._evaluate(tool, args, None, settings)
    return refusal


@pytest.mark.parametrize("where", STATES)
async def test_the_decision_is_the_same_for_every_tool_and_only_one_reason_changes(monkeypatch, where):
    changed = set()
    for tool, args in itertools.product(TOOL_TIERS, ARGUMENTS):
        off = await _refusal(monkeypatch, tool, args, STATES[where], switch=False)
        on = await _refusal(monkeypatch, tool, args, STATES[where], switch=True)
        assert (off is None) == (on is None), (tool, args)
        if off != on:
            assert off["status"] == on["status"] == "rejected"
            assert (off["rule"], on["rule"]) == ("bounds.min_altitude", "precondition.navigation_requires_airborne")
            changed.add(tool)
    assert ("move_to_relative" in changed) == (where in ("parked", "armed on the ground"))
    if where in ("flying", "unknown"):
        assert not changed


async def test_a_model_on_the_ground_is_told_to_take_off_and_not_to_fix_the_altitude(monkeypatch):
    args = {"north_m": 0, "east_m": 0, "down_m": 0, "yaw_deg": 0}
    off = await _refusal(monkeypatch, "move_to_relative", args, STATES["armed on the ground"], switch=False)
    on = await _refusal(monkeypatch, "move_to_relative", args, STATES["armed on the ground"], switch=True)
    assert "Request an altitude of at least" in off["remedy"]
    assert "Call takeoff first" in on["remedy"]


def test_it_is_off_by_default_and_every_audit_line_says_which():
    settings = SafetySettings(_env_file=None)
    assert settings.airborne_reason_first is False
    assert middleware._guards_in_force(settings)["airborne_reason_first"] is False
