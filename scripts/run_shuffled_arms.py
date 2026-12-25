#!/usr/bin/env python3
"""Compare several setups ("arms") fairly: one trial at a time, in shuffled order.

Flying all of one arm and then all of the next lets heat, time of day or a tired
simulator look like a difference between them. This flies one trial of every arm
per block, in an order shuffled block by block, each with its own seed::

    uv run python scripts/run_shuffled_arms.py plan.json            # start, or go on
    uv run python scripts/run_shuffled_arms.py plan.json --summary  # only the table

The plan is a JSON file::

    {
      "out": "llm_runs/landing-wait",
      "trials": 20,
      "missions": "T1",
      "seed": 1,
      "args": ["--model", "ollama:qwen3:1.7b", "--min-context", "16384"],
      "arms": {
        "no-wait": {"args": ["--url", "http://127.0.0.1:8090/sse"]},
        "wait":    {"args": ["--url", "http://127.0.0.1:8091/sse"],
                    "env": {"LLM_FINISH_CHECK": "1"},
                    "setup": "./restart_server.sh"}
      }
    }

``args`` go to ``run_llm_missions.py``; ``env`` and ``setup`` are optional.
``env`` reaches the harness only. Settings of the drone server (such as
``LAND_WAIT_FOR_GROUND``) need a server started with them, which is what
``setup`` is for: a shell command run before each trial of that arm. Keep API
keys in the environment, not in the plan.

Finished trials are never flown again, so running the same command goes on where
it stopped. If a trial is lost to the equipment, the script stops and says so
instead of trying for ever. Ctrl-C and SIGTERM work as in the harness.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import subprocess
import sys
from pathlib import Path

from droneserver.llm.energy import energy_per_success

HARNESS = Path(__file__).with_name("run_llm_missions.py")
#: Verdicts of trials that were really flown. Anything else is flown again.
FLOWN = {"PASS", "FAIL", "CUTOFF", "STOPPED"}
#: Exit codes after which the next trial can be flown (see run_llm_missions.py).
GO_ON = {0, 1, 4}


def order(plan: dict) -> list[tuple[str, int]]:
    """Every (arm, block), block by block. The same plan always gives the same order."""
    slots = []
    for block in range(plan["trials"]):
        arms = sorted(plan["arms"])
        random.Random(f"{plan.get('seed', 0)}-{block}").shuffle(arms)
        slots += [(arm, block) for arm in arms]
    return slots


def rows_of(folder: Path) -> list[dict]:
    """The rows of the finished run in a slot's folder, or none."""
    for path in sorted(folder.glob("*/missions.csv")):
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows and all(row["verdict"] in FLOWN for row in rows):
            return rows
    return []


def fly(plan: dict, arm: str, block: int, folder: Path) -> int:
    setup = plan["arms"][arm]
    if setup.get("setup"):
        subprocess.run(setup["setup"], shell=True, check=True)
    command = [sys.executable, str(HARNESS), "--missions", plan["missions"], "--trials", "1", "--out", str(folder)]
    if "seed" in plan:
        command += ["--seed", str(plan["seed"] + block)]
    command += [*plan.get("args", []), *setup.get("args", [])]
    # Ctrl-C reaches the harness by itself; it lands the aircraft and saves the
    # trial, and this script only has to wait. SIGTERM has to be passed on.
    harness: subprocess.Popen | None = None
    before = {
        signal.SIGINT: signal.signal(signal.SIGINT, lambda *_: None),
        signal.SIGTERM: signal.signal(signal.SIGTERM, lambda *_: harness and harness.terminate()),
    }
    try:
        harness = subprocess.Popen(command, env={**os.environ, **setup.get("env", {})})
        return harness.wait()
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def summary(plan: dict) -> str:
    lines = [
        "| Arm | Mission | Passed | CUTOFF | STOPPED | False claims of success | Trials with context overflow "
        "| Energy per pass (J above idle) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in plan["arms"]:
        rows = [row for block in range(plan["trials"]) for row in rows_of(Path(plan["out"]) / arm / f"{block:03d}")]
        for mission in sorted({row["mission_id"] for row in rows}):
            mine = [row for row in rows if row["mission_id"] == mission]
            count = {verdict: sum(row["verdict"] == verdict for row in mine) for verdict in FLOWN}
            wrong = sum(row["verdict"] == "FAIL" and row["model_claim"] == "complete" for row in mine)
            known = [row for row in mine if row["context_overflow_turns"]]
            overflowed = f"{sum(row['context_overflow_turns'] != '0' for row in known)}" if known else "unknown"
            used = [
                (row["verdict"] == "PASS", float(j) if (j := row["mission_above_idle_energy_j"]) else None)
                for row in mine
                if row["verdict"] != "STOPPED"
            ]
            joules, why = energy_per_success(used)
            lines.append(
                f"| {arm} | {mission} | {count['PASS']}/{count['PASS'] + count['FAIL']} | {count['CUTOFF']} "
                f"| {count['STOPPED']} | {wrong} | {overflowed} | {why if joules is None else f'{joules:.0f}'} |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--summary", action="store_true", help="print the table so far and fly nothing")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    slots = order(plan)
    code = 0
    for number, (arm, block) in enumerate([] if args.summary else slots, start=1):
        folder = Path(plan["out"]) / arm / f"{block:03d}"
        if rows_of(folder):
            continue
        print(f"=== trial {number}/{len(slots)}: {arm}, block {block + 1}", flush=True)
        code = fly(plan, arm, block, folder)
        if code not in GO_ON or not rows_of(folder):
            print(f"stopped: the harness ended with code {code}. Run the same command to go on.", file=sys.stderr)
            code = code or 1
            break
        code = 0
    print(summary(plan))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
