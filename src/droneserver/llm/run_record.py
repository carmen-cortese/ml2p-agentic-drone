"""``run.json``: how a run was set up, written by the run itself.

Two runs can only be compared if it is known how they differed, and settings
live in too many places to remember: this repo, the environment, the drone
server and the model server. What cannot be read is written as ``null``.

Nothing is copied wholesale. Every field is named here, so API keys, tokens,
URLs, paths and user names have no way in.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

from droneserver import __version__
from droneserver.config import REPO_ROOT
from droneserver.llm import hooks

#: Decoding and protocol options worth recording (see providers.ModelSession).
MODEL_OPTIONS = (
    "temperature",
    "seed",
    "reasoning_effort",
    "max_output_tokens",
    "timeout_s",
    "parallel_tool_calls",
    "tool_choice",
    "endpoint_only",
    "pinned_quantization",
)


def _output_of(*command: str) -> str | None:
    try:
        done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _code() -> dict[str, Any]:
    changes = _output_of("git", "status", "--porcelain")
    return {
        "version": __version__,
        "commit": _output_of("git", "rev-parse", "HEAD"),
        "uncommitted_changes": None if changes is None else bool(changes),
    }


def _machine() -> dict[str, Any]:
    mode = re.search(r"NV Power Mode:\s*(\S+)", _output_of("nvpmodel", "-q") or "")
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        #: Jetson only.
        "jetson_power_mode": mode.group(1) if mode else None,
    }


def _switches() -> dict[str, bool]:
    return {
        "LLM_ONE_CALL_PER_TURN": hooks.one_call_per_turn_enabled(),
        "LLM_STEP_PROMPT": hooks.step_prompt_enabled(),
        "LLM_GATE_TRIM_HISTORY": hooks.trim_history_enabled(),
        "LLM_FINISH_CHECK": hooks.finish_check_enabled(),
    }


class RunRecord:
    """The contents of ``run.json``. Saved again whenever more becomes known."""

    def __init__(self, config, route, started_utc: str, log) -> None:
        self._path: Path = config.out_dir / "run.json"
        self._log = log
        self.data: dict[str, Any] = {
            "started_utc": started_utc,
            "code": _code(),
            "machine": _machine(),
            "missions": config.missions,
            "trials": config.trials,
            "model": {
                "name": route.requested_model,
                "provider": route.provider.name,
                #: ``null`` = not set by us, so the server's own default applied.
                "options": {name: config.model_options.get(name) for name in MODEL_OPTIONS},
            },
            "limits": {
                "max_turns": config.limits.max_turns,
                "max_tool_calls": config.limits.max_tool_calls,
                "wall_clock_s": config.limits.wall_clock_s,
                "max_total_tokens": config.limits.max_total_tokens,
            },
            "harness_switches": _switches(),
            "telemetry_interval_s": config.telemetry_interval_s,
            "energy_measured": config.power_logger is not None,
            "tools_shown": None,
            "drone_server": {
                #: LAND_WAIT_FOR_GROUND lives in the server. Read off its replies to ``land``.
                "land_waits_for_ground": None,
                #: SAFETY_AIRBORNE_REASON_FIRST. Read off the audit log, so only with ``--audit-log``.
                "airborne_reason_first": None,
                #: Seconds an armed aircraft may sit on the ground before it disarms itself.
                "disarm_delay_s": None,
            },
        }

    def update(self, section: str, **values: Any) -> None:
        self.data[section].update(values)
        self.save()

    def save(self) -> None:
        partial = self._path.with_suffix(".json.partial")
        try:
            partial.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
            os.replace(partial, self._path)
        except (OSError, TypeError) as e:  # a record must never end a run
            self._log(f"could not write run.json: {type(e).__name__}: {e}")


def land_waited(calls) -> bool | None:
    """Did ``land`` wait for touchdown? ``None`` if no landing was accepted."""
    replies = [c.result for c in calls if c.tool == "land" and isinstance(c.result, dict)]
    if any("touched_down" in reply for reply in replies):
        return True
    return False if any(reply.get("status") == "success" for reply in replies) else None
