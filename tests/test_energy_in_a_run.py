"""The power logger plugged into a real suite around a faked drone."""

import asyncio
import csv
import time

import pytest

from droneserver.llm import runner
from droneserver.llm.energy import PowerSample
from tests.test_stop_by_hand import T1FlownPoller, _turn, suite  # noqa: F401 - suite is a fixture


class SteadyLogger:
    """5 W from start to stop, sampled every 10 ms."""

    def start(self):
        self.began = time.monotonic()

    def stop(self):
        steps = int((time.monotonic() - self.began) / 0.01) + 2
        return [PowerSample(self.began + i * 0.01, 5.0) for i in range(steps)]


class BrokenStart(SteadyLogger):
    def start(self):
        raise OSError("no such sensor")


class BrokenStop(SteadyLogger):
    def stop(self):
        raise OSError("the bus went away")


class Silent(SteadyLogger):
    def stop(self):
        return []


def _rows(cfg, name):
    with (cfg.out_dir / name).open(newline="") as fh:
        return list(csv.DictReader(fh))


#: Two requests to the model; the faked drone stays parked, so nobody has to land it.
SCRIPT = [_turn("no_such_tool"), _turn(text="MISSION COMPLETE")]


async def test_a_run_with_a_logger_writes_the_energy_and_the_samples(suite, monkeypatch):  # noqa: F811
    run_agent = runner.run_agent

    async def unhurried(**kwargs):
        await asyncio.sleep(0.05)  # a scripted mission is over in a millisecond, too short to have a joule to show
        return await run_agent(**kwargs)

    monkeypatch.setattr(runner, "run_agent", unhurried)
    monkeypatch.setattr(runner, "McpTelemetryPoller", T1FlownPoller)
    cfg, results = await suite([SCRIPT], power_logger=SteadyLogger)
    assert results[0].passed
    (trial,) = _rows(cfg, "energy.csv")
    assert float(trial["mission_module_j"]) == pytest.approx(5 * float(trial["mission_s"]), abs=0.01)
    assert float(trial["idle_before_w"]) == pytest.approx(5)
    assert trial["idle_drifted"] == "0"
    assert [r["turn"] for r in _rows(cfg, "energy_calls.csv")] == ["1", "2"]
    (mission,) = _rows(cfg, "missions.csv")
    assert float(mission["mission_module_energy_j"]) >= 0.2
    assert float(mission["mission_module_energy_j"]) == pytest.approx(float(trial["mission_module_j"]), abs=0.006)
    assert (cfg.out_dir / "energy" / "T1_t1" / "power_samples.csv").exists()
    assert "J per pass" in (cfg.out_dir / "summary.md").read_text()


@pytest.mark.parametrize("logger", [None, BrokenStart, BrokenStop, Silent])
async def test_without_samples_everything_runs_and_energy_is_missing_not_zero(suite, monkeypatch, logger):  # noqa: F811
    monkeypatch.setattr(runner, "McpTelemetryPoller", T1FlownPoller)
    log: list[str] = []
    cfg, results = await suite([SCRIPT], power_logger=logger, log=log.append)
    assert results[0].passed
    (mission,) = _rows(cfg, "missions.csv")
    assert mission["mission_module_energy_j"] == mission["mission_above_idle_energy_j"] == ""
    assert not (cfg.out_dir / "energy.csv").exists()
    assert "Missing is not zero" in (cfg.out_dir / "summary.md").read_text()
    assert any("ENERGY not measured" in line for line in log) == (logger is not None)


async def test_the_idle_readings_are_not_counted_as_flight_time(suite, monkeypatch):  # noqa: F811
    async def slow_idle(self):
        time.sleep(0.6)
        return None

    monkeypatch.setattr(runner._TrialPower, "idle", slow_idle)
    _, results = await suite([SCRIPT], power_logger=SteadyLogger)
    assert results[0].duration_s < 0.6
