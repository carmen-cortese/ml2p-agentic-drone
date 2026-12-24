"""State-based context: each turn, the model sees the present, not a transcript.

Switched on with ``LLM_STATE_CONTEXT=1`` (off by default; a disclosed change to
the benchmark, logged per trial like the other switches in hooks.py).

**Why.** In the standard harness the model gets the whole conversation every
turn: every earlier reply, with its full reasoning, and every raw tool reply.
On 2026-12-22 a local Qwen3-4B-Thinking run of T1 looped for 37 minutes
(llm_runs/20261222T201616Z_local-qwen3_4b-T1-allow9/RUN_NOTES.md): the drone
disarmed itself on the ground while the model thought, and the model reasoned
from an "armed: true" reply that was minutes stale, re-reading its own wrong
guesses each turn as the request grew from 1.7k to 9.4k tokens.

**What the model gets instead.** Every request is rebuilt from scratch: the
unchanged system prompt, plus one message with, in this order,

* the operator's mission, word for word, labelled with when and where it was
  given (T+00:00, and where the drone was then);
* the actions so far: each tool call with its time since the mission started
  and its outcome (shortened), refusals with their rule and reason;
* the latest result in full, and the model's own last visible note, if any;
* the drone's state, read fresh just before the request is sent (armed, in
  the air, height above home, position as metres north/east of the launch
  point),
  each with how long it has been that way, measured from the flight
  recorder's samples;
* the time now, the last call and the last call that was not a get_ query,
  with how long ago each was sent.

The order matters on slow hardware. The mission and the action log only ever
grow, so they come first and the model server can reuse them from its prompt
cache; only the part from the latest result down is read again each turn.
(With the state block first, a 2026-12-22 run's turns slowed from 9 s to 44 s
as the log grew.) The "for how long" figures are there because a 4B model,
held at 20 m for four minutes, never worked out from the timestamps that its
ten-second hold was long done.

Why the mission is labelled: it is repeated in every fresh message, so words
like "now", "here" and "where it is standing" would otherwise read as this
turn's position. On 2026-12-23 a T2 run ("60 metres due north of where it is
standing now") added another 60 m every turn until the geofence stopped it at
360 m. The operator's words stay as written; the label says what they refer to.

Earlier replies, their reasoning and earlier raw tool replies are left out.
The tool list, the tools and the safety layer are unchanged.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from droneserver.llm.verdicts import distance_m

#: Reads the drone's state now. Returns an object with ``t``, ``armed``,
#: ``in_air``, ``relative_altitude_m``, ``latitude_deg`` and ``longitude_deg``
#: (a :class:`~droneserver.llm.mcp_session.TelemetrySample`), or None.
StateReader = Callable[[], Awaitable[Any]]

#: Returns the flight recorder's samples so far, oldest first (the poller's
#: ``samples`` list), for the "for how long" figures.
History = Callable[[], list]

#: Results in the action log are cut to this many characters (every line,
#: so earlier lines never change and stay cacheable); the latest result is
#: also shown whole, up to LATEST_RESULT_CHARS.
OLDER_RESULT_CHARS = 240
LATEST_RESULT_CHARS = 2000
#: "Holding" tolerances for the "for how long" figures.
SAME_HEIGHT_M = 1.0
SAME_PLACE_M = 2.0
#: The model's own last note, cut to this length.
NOTE_CHARS = 600


@dataclass
class StateContext:
    """Builds the one message the model sees each turn (see the module docstring)."""

    mission: str
    read_state: StateReader
    #: The launch point, for "distance from launch". None leaves it out.
    launch: tuple[float, float] | None = None
    #: Mission start, for the "T+mm:ss" times. Set by the agent loop if unset.
    started_at: float | None = None
    #: The recorder's samples, for "for how long". None leaves those out.
    history: History | None = None
    #: Where the drone was when the mission was given: the first reading.
    origin: Any = None

    async def render(self, run: Any) -> str:
        """The message for the next request, given the run so far (an AgentRun)."""
        now = time.time()
        if self.started_at is None:
            self.started_at = now
        try:
            sample = await self.read_state()
        except Exception:  # noqa: BLE001 - a failed read is reported, not raised
            sample = None
        if self.origin is None and sample is not None:
            self.origin = sample
        try:
            history = list(self.history()) if self.history is not None else []
        except Exception:  # noqa: BLE001 - the figures are a help, not essential
            history = []
        return render_message(self.mission, sample, run, now, self.started_at, self.launch, history, self.origin)


def render_message(
    mission: str,
    sample: Any,
    run: Any,
    now: float,
    started_at: float,
    launch: tuple[float, float] | None = None,
    history: list | None = None,
    origin: Any = None,
) -> str:
    out = [_mission_heading(origin, launch, started_at), mission.strip(), ""]

    # -- actions so far: only ever grows, so it stays in the prompt cache ----
    actions = _actions(run, started_at)
    if not actions:
        out.append("ACTIONS SO FAR: none yet.")
    else:
        out.append("ACTIONS SO FAR (oldest first; T+ is time since the mission started):")
        for i, (_, line) in enumerate(actions, start=1):
            out.append(f"{i}. {line}")
    out.append("")

    # -- from here down changes every turn -----------------------------------
    calls = list(getattr(run, "calls", []) or [])
    if calls:
        latest = calls[-1]
        out.append(f"LATEST RESULT, in full ({latest.tool}):")
        out.append(_outcome(latest, LATEST_RESULT_CHARS))
        out.append("")
    note = _last_note(run)
    if note:
        out.append("YOUR LAST NOTE:")
        out.append(note)
        out.append("")

    if sample is None:
        out.append("CURRENT DRONE STATE: unavailable - the state could not be read just now.")
    else:
        track = [x for x in (history or []) if getattr(x, "t", 0) >= started_at - 1 and x is not sample]
        track = sorted(track + [sample], key=lambda x: x.t)
        age = max(0.0, now - float(sample.t))
        out.append(f"CURRENT DRONE STATE (read {age:.1f} s ago, at {_clock(sample.t, started_at)}):")
        out.append(f"- armed: {_yes_no(sample.armed)}{_for(track, 'armed', sample.armed, now)}")
        out.append(f"- in the air: {_yes_no(sample.in_air)}{_for(track, 'in_air', sample.in_air, now)}")
        alt = sample.relative_altitude_m
        if alt is None:
            out.append("- height above home: unknown")
        else:
            held = _held(
                track,
                lambda x: x.relative_altitude_m is not None and abs(x.relative_altitude_m - alt) <= SAME_HEIGHT_M,
                now,
            )
            out.append(f"- height above home: {alt:.1f} m{_within(held, f'{SAME_HEIGHT_M:g} m of this height')}")
        lat, lon = sample.latitude_deg, sample.longitude_deg
        if lat is None or lon is None:
            out.append("- position: unknown")
        else:
            where = f"- position: {lat:.6f}, {lon:.6f}"
            if launch is not None:
                where += f" ({_offset_words(launch, (lat, lon))} of the launch point)"
            held = _held(
                track,
                lambda x: (
                    x.latitude_deg is not None
                    and x.longitude_deg is not None
                    and distance_m((lat, lon), (x.latitude_deg, x.longitude_deg)) <= SAME_PLACE_M
                ),
                now,
            )
            out.append(where + _within(held, f"{SAME_PLACE_M:g} m of here"))
    out.append("")

    line = f"NOW: {_clock(now, started_at)}."
    timed = [c for c in calls if getattr(c, "started_at", None) is not None]
    if timed:
        line += f" Last call: {_when(timed[-1], now, started_at)}."
        # The model's get_* checks would otherwise hide the last thing it told
        # the drone to do, which is what "how long have I been holding" needs.
        commands = [c for c in timed if not c.tool.startswith("get_")]
        if commands and commands[-1] is not timed[-1]:
            line += f" Last command that was not a get_ query: {_when(commands[-1], now, started_at)}."
    out.append(line)
    return "\n".join(out)


def _mission_heading(origin: Any, launch: tuple[float, float] | None, started_at: float) -> str:
    """Says when the (repeated) mission was given and where the drone was then."""
    head = "MISSION (from the operator, given at T+00:00"
    lat = getattr(origin, "latitude_deg", None)
    lon = getattr(origin, "longitude_deg", None)
    if lat is None or lon is None:
        return head + "; it is repeated here every turn):"
    if launch is None:
        place = f"at {lat:.6f}, {lon:.6f}"
    elif distance_m(launch, (lat, lon)) <= SAME_PLACE_M:
        place = "at the launch point"
    else:
        place = f"{_offset_words(launch, (lat, lon))} of the launch point"
    alt = getattr(origin, "relative_altitude_m", None)
    if alt is not None:
        place += " on the ground" if abs(alt) < SAME_HEIGHT_M else f", {alt:.1f} m above home"
    return (
        f"{head}, when the drone was {place}. It is repeated here every turn: words like "
        '"now" or "here" in it refer to that moment and place, not to the drone\'s position now):'
    )


def _offset_words(origin: tuple[float, float], point: tuple[float, float]) -> str:
    """ "60.0 m north and 0.0 m east" (south/west for negative): point relative to origin."""
    north = distance_m(origin, (point[0], origin[1])) * (1 if point[0] >= origin[0] else -1)
    east = distance_m((point[0], origin[1]), point) * (1 if point[1] >= origin[1] else -1)
    ns = f"{abs(north):.1f} m {'north' if north >= 0 else 'south'}"
    ew = f"{abs(east):.1f} m {'east' if east >= 0 else 'west'}"
    return f"{ns} and {ew}"


def _when(call: Any, now: float, started_at: float) -> str:
    return (
        f"{call.tool}({_args(call.arguments)}) at {_clock(call.started_at, started_at)}, "
        f"{_duration(now - call.started_at)} ago"
    )


def _for(track: list, field: str, value: Any, now: float) -> str:
    """ " (for 4 min 10 s)": how long ``field`` has had its current value.

    Counted from the first sample of the unbroken run of that value; samples
    that did not read the field (None) neither break nor start the run.
    """
    if value is None:
        return ""
    since = None
    for x in reversed(track):
        v = getattr(x, field, None)
        if v is None:
            continue
        if bool(v) != bool(value):
            break
        since = x.t
    if since is None:
        return ""
    return f" (for {_duration(now - since)})"


def _held(track: list, same, now: float) -> float | None:
    """Seconds the samples have satisfied ``same`` without a break, up to now."""
    since = None
    for x in reversed(track):
        if not same(x):
            break
        since = x.t
    return None if since is None else now - since


def _within(held: float | None, what: str) -> str:
    return "" if held is None else f" (within {what} for {_duration(held)})"


def _duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} s"
    return f"{seconds // 60} min {seconds % 60} s"


def _actions(run: Any, started_at: float) -> list[tuple[float | None, str]]:
    """Every call the model made, in order, as (time sent, one line)."""
    entries: list[tuple[int, int, float | None, str]] = []
    for call in getattr(run, "calls", []) or []:
        when = getattr(call, "started_at", None)
        line = (
            f"{_clock(when, started_at)} {call.tool}({_args(call.arguments)}) -> {_outcome(call, OLDER_RESULT_CHARS)}"
        )
        entries.append((call.turn, call.seq, when, line))
    for gated in getattr(run, "gated", []) or []:
        line = f"{gated.tool}({_args(gated.arguments)}) -> NOT EXECUTED (held back: {gated.rule})"
        entries.append((gated.turn, gated.seq, None, line))
    entries.sort(key=lambda e: (e[0], e[1]))
    return [(when, line) for _, _, when, line in entries]


def _outcome(call: Any, limit: int) -> str:
    status = getattr(call, "status", "")
    if status == "rejected":
        rule = getattr(call, "rule", None) or "safety rule"
        return f"REFUSED [{rule}]: {_cut(getattr(call, 'error', None) or '', limit)}"
    if status == "client_rejected":
        return f"NOT SENT: {_cut(getattr(call, 'error', None) or '', limit)}"
    result = getattr(call, "result", None)
    if result:
        return f"{status}: {_cut(json.dumps(result, default=str, separators=(', ', ': ')), limit)}"
    error = getattr(call, "error", None)
    return f"{status}: {_cut(error, limit)}" if error else status


def _last_note(run: Any) -> str:
    turns = getattr(run, "turns", []) or []
    if not turns:
        return ""
    return _cut((turns[-1].text or "").strip(), NOTE_CHARS)


def _args(arguments: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in (arguments or {}).items())


def _clock(t: float | None, started_at: float) -> str:
    if t is None:
        return "T+?"
    seconds = max(0, int(round(float(t) - started_at)))
    return f"T+{seconds // 60:02d}:{seconds % 60:02d}"


def _yes_no(value: Any) -> str:
    return "unknown" if value is None else ("yes" if value else "no")


def _cut(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"
