"""Energy accounting: from timestamped power samples to joules per part of a trial.

**Who this is for:** anyone reading ``energy.csv`` and ``energy_calls.csv``, or
connecting a power sensor to the harness.

This file does arithmetic only. It does not read a sensor. A power logger is
plugged in with ``--power-logger module:callable`` (see :class:`PowerLogger`);
without one, energy is reported as missing, never as zero.

**The parts.** One trial is cut into parts that do not overlap and add up to
the whole:

=============  ==============================================================
``loading``    the warm-up request before the mission, which loads the model
``calls``      while a request to the model is open
``tail``       the second after each reply, when power is still falling
``remaining``  the rest of the time the model was flying: tool calls, waiting
``descent``    from the model's last word until the aircraft is down and
               disarmed, whoever landed it
=============  ==============================================================

The *mission* is everything but ``loading``, which is ours and not the model's.
Every part is given twice: the energy the module drew, and the part of it above
the idle power measured just before the mission.

**The older number.** ``estimated_incremental_energy_j`` in ``energy_calls.csv``
is computed as in earlier runs: module energy in the call's own window minus
idle power times its duration, blank if a sample gap over ``MAX_GAP_S`` falls
inside. It leaves out the tail, so it favours settings with many short calls.
"""

from __future__ import annotations

import bisect
import csv
import importlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

#: Samples further apart than this are a gap. Power inside it is a straight line
#: between its two ends, and the seconds and joules so filled in are reported.
MAX_GAP_S = 0.3
#: A longer gap is not filled in: the energy of that part is missing.
MAX_BRIDGED_GAP_S = 1.0
#: How long after a reply still counts as the ``tail`` of that call.
TAIL_S = 1.0
#: Idle power before and after a trial may differ by this much before it is flagged.
IDLE_DRIFT_LIMIT = 0.05

PARTS = ("loading", "calls", "tail", "remaining", "descent")
MISSION_PARTS = PARTS[1:]

#: Start and end, in ``time.monotonic()`` seconds.
Window = tuple[float, float]


@dataclass(frozen=True)
class PowerSample:
    monotonic_s: float
    module_power_w: float


class PowerLogger(Protocol):
    """What a power sensor has to look like to be plugged in.

    ``--power-logger module:callable`` names something that takes no arguments
    and returns one of these. It is made once per trial. ``start`` begins
    sampling and returns; the sampling itself must not block (use a thread).
    ``stop`` ends it and returns the samples, stamped with ``time.monotonic()``,
    leaving out any reading that failed.
    """

    def start(self) -> None: ...

    def stop(self) -> Sequence[PowerSample]: ...


def load_power_logger(spec: str):
    """The callable named by ``module:callable``."""
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"--power-logger must look like module:callable, not {spec!r}")
    return getattr(importlib.import_module(module), name)


def read_power_samples(path: Path) -> list[PowerSample]:
    """Samples from a ``power_samples.csv``. Rows without a reading are left out."""
    with path.open(newline="") as fh:
        return [
            PowerSample(float(row["monotonic_s"]), float(row["module_power_w"]))
            for row in csv.DictReader(fh)
            if row["module_power_w"] and row.get("status", "ok") == "ok"
        ]


@dataclass
class TrialTimes:
    """When each stage of a trial happened."""

    started: float
    model_done: float
    landed: float
    #: One window per request to the model, failed ones included.
    calls: list[Window] = field(default_factory=list)
    warm_up: Window | None = None
    idle_before: Window | None = None
    idle_after: Window | None = None


@dataclass
class Energy:
    """Energy over some stretch of time. ``None`` means not known."""

    seconds: float = 0.0
    module_j: float | None = 0.0
    #: How much of the time, and of the energy, was filled in across gaps.
    gap_s: float = 0.0
    gap_j: float = 0.0

    def __add__(self, other: Energy) -> Energy:
        known = self.module_j is not None and other.module_j is not None
        return Energy(
            self.seconds + other.seconds,
            self.module_j + other.module_j if known else None,  # type: ignore[operator]
            self.gap_s + other.gap_s,
            self.gap_j + other.gap_j,
        )

    @property
    def mean_w(self) -> float | None:
        return self.module_j / self.seconds if self.module_j is not None and self.seconds > 0 else None

    def above(self, idle_w: float | None) -> float | None:
        if self.module_j is None or idle_w is None:
            return None
        return self.module_j - idle_w * self.seconds


@dataclass
class TrialEnergy:
    parts: dict[str, Energy]
    calls: list[Energy]
    idle_before_w: float | None
    idle_after_w: float | None

    @property
    def whole(self) -> Energy:
        return sum((self.parts[p] for p in PARTS), Energy())

    @property
    def mission(self) -> Energy:
        return sum((self.parts[p] for p in MISSION_PARTS), Energy())

    @property
    def idle_drift(self) -> float | None:
        """How much idle power changed over the trial, as a fraction of the first reading."""
        if not self.idle_before_w or self.idle_after_w is None:
            return None
        return self.idle_after_w / self.idle_before_w - 1

    def row(self) -> dict[str, object]:
        """One row of ``energy.csv``."""
        out: dict[str, object] = {}
        for name, energy in [("whole", self.whole), ("mission", self.mission), *self.parts.items()]:
            out[f"{name}_s"] = round(energy.seconds, 3)
            out[f"{name}_module_j"] = _shown(energy.module_j)
            out[f"{name}_above_idle_j"] = _shown(energy.above(self.idle_before_w))
        drift = self.idle_drift
        out["idle_before_w"] = _shown(self.idle_before_w)
        out["idle_after_w"] = _shown(self.idle_after_w)
        out["idle_drift"] = _shown(drift)
        out["idle_drifted"] = "" if drift is None else int(abs(drift) > IDLE_DRIFT_LIMIT)
        out["gap_s"] = round(self.whole.gap_s, 3)
        out["gap_j"] = round(self.whole.gap_j, 3)
        return out

    def call_rows(self) -> list[dict[str, object]]:
        """One row of ``energy_calls.csv`` per request to the model."""
        return [
            {
                "turn": turn,
                "duration_s": round(energy.seconds, 3),
                "module_energy_j": _shown(energy.module_j),
                "baseline_w": _shown(self.idle_before_w),
                "estimated_incremental_energy_j": "" if energy.gap_s else _shown(energy.above(self.idle_before_w)),
                "gap_s": round(energy.gap_s, 3),
                "gap_j": round(energy.gap_j, 3),
            }
            for turn, energy in enumerate(self.calls, start=1)
        ]


def account(samples: Sequence[PowerSample], times: TrialTimes) -> TrialEnergy:
    """Split one trial's energy into :data:`PARTS`."""
    samples = sorted(samples, key=lambda s: s.monotonic_s)
    parts = {name: Energy() for name in PARTS}
    if times.warm_up:
        start, end = times.warm_up
        limit = times.idle_before[0] if times.idle_before else times.started
        parts["loading"] = energy_between(samples, start, min(end + TAIL_S, limit))
    for name, start, end in _pieces(times):
        parts[name] = parts[name] + energy_between(samples, start, end)
    return TrialEnergy(
        parts,
        [energy_between(samples, start, end) for start, end in times.calls],
        _mean_power(samples, times.idle_before),
        _mean_power(samples, times.idle_after),
    )


def _pieces(times: TrialTimes) -> Iterable[tuple[str, float, float]]:
    """The mission from start to landing, as pieces that touch and never overlap."""

    def quiet(start: float, end: float) -> Iterable[tuple[str, float, float]]:
        """Time with no request open: the model's until it finished, the descent after."""
        middle = min(max(times.model_done, start), end)
        if middle > start:
            yield "remaining", start, middle
        if end > middle:
            yield "descent", middle, end

    at = times.started
    for i, (start, end) in enumerate(times.calls):
        yield from quiet(at, start)
        yield "calls", start, end
        following = times.calls[i + 1][0] if i + 1 < len(times.calls) else times.landed
        at = min(end + TAIL_S, following)
        yield "tail", end, at
    yield from quiet(at, times.landed)


def energy_between(samples: Sequence[PowerSample], start: float, end: float) -> Energy:
    """Module energy from ``start`` to ``end``, with straight lines between samples."""
    if end <= start:
        return Energy()
    seconds = end - start
    first = bisect.bisect_right(samples, start, key=lambda s: s.monotonic_s) - 1
    if first < 0 or samples[-1].monotonic_s < end:
        return Energy(seconds, None)  # the samples do not cover it
    total = Energy(seconds, 0.0)
    joules = 0.0
    for a, b in zip(samples[first:], samples[first + 1 :]):
        if a.monotonic_s >= end:
            break
        spacing = b.monotonic_s - a.monotonic_s
        low, high = max(start, a.monotonic_s), min(end, b.monotonic_s)
        if high <= low:
            continue
        if spacing > MAX_BRIDGED_GAP_S:
            return Energy(seconds, None)
        middle = (low + high) / 2 - a.monotonic_s
        piece = (a.module_power_w + (b.module_power_w - a.module_power_w) * middle / spacing) * (high - low)
        joules += piece
        if spacing > MAX_GAP_S:
            total.gap_s += high - low
            total.gap_j += piece
    total.module_j = joules
    return total


def _mean_power(samples: Sequence[PowerSample], window: Window | None) -> float | None:
    return energy_between(samples, *window).mean_w if window else None


def energy_per_success(trials: Sequence[tuple[bool, float | None]]) -> tuple[float | None, str]:
    """All the energy a setting used, failed trials included, per passed trial.

    ``trials`` is ``(passed, joules)`` for every trial the model flew. Returns
    the figure and, when there is none, the reason.
    """
    missing = sum(1 for _, joules in trials if joules is None)
    if not trials:
        return None, "no trials"
    if missing:
        return None, f"energy is missing for {missing} of {len(trials)} trials"
    total = sum(joules for _, joules in trials if joules is not None)
    passes = sum(1 for passed, _ in trials if passed)
    if not passes:
        return None, f"no trial passed; {total:.0f} J were used"
    return total / passes, ""


def _shown(value: float | None) -> object:
    return "" if value is None else round(value, 4)
