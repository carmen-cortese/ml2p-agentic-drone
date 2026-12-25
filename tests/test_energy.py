"""Energy accounting on made-up power traces whose joules can be worked out by hand."""

import pytest

from droneserver.llm.energy import (
    PARTS,
    PowerSample,
    TrialTimes,
    account,
    energy_between,
    energy_per_success,
    load_power_logger,
    read_power_samples,
)


def _trace(level, start=0.0, end=60.0, step=0.1, skip=()):
    """Samples of ``level(t)`` watts, leaving out the times inside ``skip`` windows."""
    count = round((end - start) / step)
    times = [round(start + i * step, 3) for i in range(count + 1)]
    return [PowerSample(t, level(t)) for t in times if not any(a < t < b for a, b in skip)]


#: Warm-up 0-5, idle 10-20, two calls inside a mission from 20 to 40, landed at 50.
TIMES = TrialTimes(
    started=20,
    model_done=40,
    landed=50,
    calls=[(20, 25), (30, 40)],
    warm_up=(0, 5),
    idle_before=(10, 20),
    idle_after=(50, 60),
)


def test_the_parts_add_up_to_the_whole():
    energy = account(_trace(lambda t: 4 + (t % 7)), TIMES)
    assert sum(energy.parts[p].module_j for p in PARTS) == pytest.approx(energy.whole.module_j)
    assert energy.whole.seconds == pytest.approx(6 + 30)  # warm-up with its tail, then the mission
    # ... and to the same energy measured in one piece, so nothing is lost between them.
    in_one = energy_between(_trace(lambda t: 4 + (t % 7)), 20, 50)
    assert energy.mission.module_j == pytest.approx(in_one.module_j)


def test_each_part_gets_its_own_time_and_energy():
    energy = account(_trace(lambda t: 5.0), TIMES)
    seconds = {name: part.seconds for name, part in energy.parts.items()}
    assert seconds == pytest.approx({"loading": 6, "calls": 15, "tail": 2, "remaining": 4, "descent": 9})
    assert energy.parts["calls"].module_j == pytest.approx(75)
    assert energy.parts["calls"].above(energy.idle_before_w) == pytest.approx(0)


def test_the_tail_is_counted_but_kept_out_of_the_per_call_number():
    # 3 W idle, 13 W during the first call and for one second after it.
    samples = _trace(lambda t: 13.0 if 20 <= t <= 26 else 3.0)
    energy = account(samples, TIMES)
    first = energy.call_rows()[0]
    assert first["estimated_incremental_energy_j"] == pytest.approx(50, abs=1.1)
    assert energy.parts["tail"].above(energy.idle_before_w) == pytest.approx(10, abs=1.1)


def test_calls_closer_together_than_the_tail_do_not_overlap():
    times = TrialTimes(started=0, model_done=10, landed=10, calls=[(0, 5), (5.4, 10)])
    energy = account(_trace(lambda t: 2.0, end=10), times)
    assert energy.parts["tail"].seconds == pytest.approx(0.4)
    assert energy.whole.module_j == pytest.approx(20)


def test_a_short_gap_is_filled_in_and_marked_and_blanks_only_the_older_number():
    energy = account(_trace(lambda t: 10.0, skip=[(22.0, 22.5)]), TIMES)
    first, second = energy.call_rows()
    assert first["module_energy_j"] == pytest.approx(50)
    assert (first["gap_s"], first["gap_j"]) == (pytest.approx(0.5), pytest.approx(5))
    assert first["estimated_incremental_energy_j"] == ""
    assert second["estimated_incremental_energy_j"] == pytest.approx(0)
    assert energy.whole.gap_s == pytest.approx(0.5)


def test_a_long_gap_makes_the_part_missing_and_never_zero():
    row = account(_trace(lambda t: 10.0, skip=[(22.0, 24.0)]), TIMES).row()
    assert row["calls_module_j"] == row["whole_module_j"] == row["mission_above_idle_j"] == ""
    assert row["descent_module_j"] == pytest.approx(90)


@pytest.mark.parametrize("samples", [[], _trace(lambda t: 10.0, end=45)])
def test_time_the_samples_do_not_cover_is_missing(samples):
    row = account(samples, TIMES).row()
    assert row["descent_module_j"] == row["whole_module_j"] == row["idle_after_w"] == ""


def test_without_an_idle_reading_only_the_gross_energy_is_known():
    row = account(_trace(lambda t: 5.0), TrialTimes(started=20, model_done=40, landed=50, calls=[(20, 25)])).row()
    assert row["mission_module_j"] == pytest.approx(150)
    assert row["mission_above_idle_j"] == ""


@pytest.mark.parametrize("after, flagged", [(4.1, 0), (4.4, 1), (3.6, 1)])
def test_idle_drift_over_five_percent_is_flagged(after, flagged):
    row = account(_trace(lambda t: after if t >= 49.95 else 4.0), TIMES).row()
    assert row["idle_drifted"] == flagged


def test_energy_per_success_counts_the_failures_too():
    assert energy_per_success([(True, 100.0), (False, 50.0), (True, 150.0)]) == (150.0, "")


def test_energy_per_success_says_why_there_is_no_figure():
    assert energy_per_success([]) == (None, "no trials")
    assert energy_per_success([(False, 40.0)]) == (None, "no trial passed; 40 J were used")
    assert energy_per_success([(True, 40.0), (True, None)]) == (None, "energy is missing for 1 of 2 trials")


def test_failed_readings_are_left_out(tmp_path):
    path = tmp_path / "power_samples.csv"
    path.write_text(
        "unix_s,monotonic_s,voltage_v,current_a,module_power_w,status\n"
        "100,1.0,5.0,1.0,5.0,ok\n100.1,1.1,,,,error\n100.2,1.2,5.0,2.0,10.0,ok\n"
    )
    assert read_power_samples(path) == [PowerSample(1.0, 5.0), PowerSample(1.2, 10.0)]


def test_the_logger_is_named_as_module_and_callable():
    assert load_power_logger("droneserver.llm.energy:PowerSample") is PowerSample
    with pytest.raises(ValueError, match="module:callable"):
        load_power_logger("droneserver.llm.energy")
