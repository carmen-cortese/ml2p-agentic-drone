"""Per-turn context log: exactly what the model was sent, turn by turn.

The transcript (``transcripts/<mission>_t<n>.md``) is rendered once, at the end
of a trial, from the final message history. That is not always what the model
saw on a given turn: ``LLM_GATE_TRIM_HISTORY`` rewrites earlier replies,
``LLM_DRONE_STATE`` adds state to tool replies, and ``LLM_TOOL_ALLOWLIST``
narrows the tool list. To debug the harness you need the request itself.

This module writes two files per trial, in ``<run>/context/``:

``<mission>_t<n>.jsonl``  one line per turn: the full request body as sent
                          (system prompt, every message, every tool schema,
                          sampling settings) and the model's verbatim reply.
                          The ground truth; nothing is summarised.
``<mission>_t<n>.md``     the same, readable: per turn, only what is new since
                          the previous turn, plus the reply. Tool schemas and
                          settings are printed in full the first time and
                          again only if they change.

Both files are appended and flushed after every turn, so a trial that crashes
or hangs still leaves everything up to the last request. Writing the log never
changes what the model is sent, and a failure to write it never stops a trial.
API keys travel in HTTP headers, not in the request body, so none are logged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

#: Client-side harness switches recorded at the top of each readable log, so a
#: log can be read without the run's console output beside it.
SWITCHES = (
    "LLM_STATE_CONTEXT",
    "LLM_TOOL_ALLOWLIST",
    "LLM_ONE_CALL_PER_TURN",
    "LLM_GATE_TRIM_HISTORY",
    "LLM_STEP_PROMPT",
    "LLM_DRONE_STATE",
)


class ContextLog:
    """Appends one record per model turn to a JSONL file and a Markdown file."""

    def __init__(self, directory: Path, stem: str, header: dict[str, Any] | None = None) -> None:
        self.jsonl_path = directory / f"{stem}.jsonl"
        self.md_path = directory / f"{stem}.md"
        self._previous_messages: list = []
        self._previous_tools_hash = ""
        self._previous_settings: dict | None = None
        self.errors: list[str] = []
        header = dict(header or {})
        header.setdefault("switches", {name: os.environ.get(name, "") for name in SWITCHES})
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self._write_both(
                {"record": "header", "written_at_unix_s": round(time.time(), 3), **header},
                _md_header(stem, header),
                mode="w",
            )
        except Exception as e:  # noqa: BLE001 - the log must never end a trial
            self.errors.append(f"the header: {type(e).__name__}: {e}")

    def record(self, turn_index: int, request: dict | None, reply: dict | None, turn: Any = None) -> None:
        """Log one turn. ``reply`` is None when the request failed (no answer)."""
        try:
            self._record(turn_index, request, reply, turn)
        except Exception as e:  # noqa: BLE001 - the log must never end a trial
            self.errors.append(f"turn {turn_index}: {type(e).__name__}: {e}")

    def _record(self, turn_index: int, request: dict | None, reply: dict | None, turn: Any) -> None:
        stats = _turn_stats(turn)
        line = {
            "record": "turn",
            "turn": turn_index,
            "logged_at_unix_s": round(time.time(), 3),
            "request": request,
            "reply": reply,
            "stats": stats,
        }
        self._write_both(line, self._md_turn(turn_index, request, reply, stats))

    # -- readable rendering -------------------------------------------------

    def _md_turn(self, turn_index: int, request: dict | None, reply: dict | None, stats: dict) -> str:
        out = [f"\n---\n\n## Turn {turn_index}\n"]
        if request is None:
            out.append("_No request body was captured for this turn._\n")
        else:
            messages = request.get("messages") or []
            tools = request.get("tools") or []
            settings = {k: v for k, v in request.items() if k not in ("messages", "tools")}

            # New = everything after the part this request shares with the last
            # one. Normally that is the previous reply and its tool results; a
            # trimmed reply counts as new, and with LLM_STATE_CONTEXT (which
            # rebuilds the request every turn) the state message always is.
            kept = 0
            for before, now in zip(self._previous_messages, messages):
                if before != now:
                    break
                kept += 1
            new = messages[kept:]
            out.append(
                f"Request: {len(messages)} messages in total, {len(new)} new or changed since the previous turn; "
                f"{len(tools)} tools.\n"
            )
            if self._previous_messages and kept < len(self._previous_messages):
                out.append(
                    f"_{len(self._previous_messages) - kept} message(s) from the previous request are not in this "
                    "one as they were: they were changed or dropped._\n"
                )

            if settings != self._previous_settings:
                label = "Request settings" if self._previous_settings is None else "Request settings (changed)"
                out.append(f"### {label}\n\n{_fenced(settings)}\n")
                self._previous_settings = settings

            tools_hash = hashlib.sha256(json.dumps(tools, sort_keys=True, default=str).encode()).hexdigest()[:12]
            names = ", ".join(_tool_name(t) for t in tools) or "(none)"
            if tools_hash != self._previous_tools_hash:
                label = "Tools shown to the model" if not self._previous_tools_hash else "Tools (changed)"
                out.append(f"### {label} ({len(tools)}, sha256 {tools_hash})\n\n{names}\n\n")
                out.append(f"<details><summary>Full tool schemas</summary>\n\n{_fenced(tools)}\n</details>\n")
                self._previous_tools_hash = tools_hash
            else:
                out.append(f"Tools: unchanged ({len(tools)}, sha256 {tools_hash}).\n")

            out.append("### New messages in the context\n")
            for offset, message in enumerate(new):
                out.append(_md_message(kept + offset, message))
            self._previous_messages = messages

        out.append("### Model reply\n")
        if reply is None:
            out.append("_No reply: the request failed. See the trial log for the error._\n")
        else:
            out.append(_fenced(reply) + "\n")
        if stats:
            out.append("Stats: " + ", ".join(f"{k}={v}" for k, v in stats.items()) + "\n")
        return "\n".join(out)

    def _write_both(self, line: dict, markdown: str, mode: str = "a") -> None:
        with self.jsonl_path.open(mode, encoding="utf-8") as fh:
            fh.write(json.dumps(line, default=str) + "\n")
        with self.md_path.open(mode, encoding="utf-8") as fh:
            fh.write(markdown)


def snapshot(value: Any) -> Any:
    """A deep copy, so later edits to the live history do not rewrite the log."""
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001
        return json.loads(json.dumps(value, default=str))


def _turn_stats(turn: Any) -> dict:
    if turn is None:
        return {}
    keys = (
        "finish_reason",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "decision_latency_ms",
        "attempts",
    )
    stats = {k: getattr(turn, k) for k in keys if hasattr(turn, k)}
    if "decision_latency_ms" in stats:
        stats["decision_latency_ms"] = round(float(stats["decision_latency_ms"]), 1)
    return stats


def _md_header(stem: str, header: dict) -> str:
    out = [f"# Model context, turn by turn - {stem}\n"]
    for key, value in header.items():
        if key == "switches":
            continue
        out.append(f"- {key}: {value}")
    switches = header.get("switches") or {}
    if switches:
        out.append("\nHarness switches (client side):\n")
        out.extend(f"- `{name}` = " + (f"`{value}`" if value else "not set") for name, value in switches.items())
    out.append(
        "\nEach turn shows only what was added to the context since the previous turn. "
        "The `.jsonl` file beside this one has every full request.\n"
    )
    return "\n".join(out) + "\n"


def _md_message(index: int, message: Any) -> str:
    if not isinstance(message, dict):
        return f"**[{index}]**\n\n{_fenced(message)}\n"
    role = message.get("role", "?")
    rest = {k: v for k, v in message.items() if k != "role"}
    content = rest.get("content")
    if set(rest) == {"content"} and isinstance(content, str):
        parsed = _maybe_json(content)
        body = _fenced(parsed) if parsed is not None else "```\n" + content + "\n```"
    else:
        if isinstance(content, str):
            parsed = _maybe_json(content)
            if parsed is not None:
                rest = {**rest, "content": parsed}
        body = _fenced(rest)
    return f"**[{index}] {role}**\n\n{body}\n"


def _maybe_json(text: str) -> Any:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def _fenced(value: Any) -> str:
    return "```json\n" + json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n```"


def _tool_name(tool: Any) -> str:
    if not isinstance(tool, dict):
        return "?"
    if "function" in tool and isinstance(tool["function"], dict):
        return str(tool["function"].get("name", "?"))
    return str(tool.get("name", "?"))
