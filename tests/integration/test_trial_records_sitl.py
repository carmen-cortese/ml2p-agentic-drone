"""One scripted flight with the switches off and one with them on, in the simulator.

The harness runs as its own process. The "model" is a local HTTP server that
speaks like Ollama and follows a fixed script, mistakes included, so what is
tested is the harness and the drone server and never a model.
"""

import csv
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from droneserver.llm.energy import PowerSample
from droneserver.llm.hooks import FINISH_REMINDER
from tests.integration.conftest import FUNCTIONAL_ENV, REPO_ROOT, running_server
from tests.integration.mcp_client import MCPToolClient

pytestmark = pytest.mark.sitl

CONTEXT = 4096
#: Breaks two rules at once on the ground: too low, and not airborne.
DOWN = {"north_m": 0, "east_m": 0, "down_m": 1, "yaw_deg": 0}


class SteadyPower:
    """A power logger that always reads 5 W. The harness loads it by name."""

    def start(self):
        self.began = time.monotonic()

    def stop(self):
        steps = int((time.monotonic() - self.began) / 0.1) + 2
        return [PowerSample(self.began + i * 0.1, 5.0) for i in range(steps)]


class ScriptedOllama(BaseHTTPRequestHandler):
    """Arm, move while still on the ground, take off, land, say nothing, wait, finish."""

    def _send(self, answer):
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"version": "scripted", "models": [{"name": "qwen3:1.7b", "context_length": CONTEXT}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            return self._send({"details": {"quantization_level": "Q4_K_M"}})
        self.server.requests.append(request)
        name, arguments = self._next(request["messages"]) if "max_tokens" not in request else (None, "x")
        message = {"role": "assistant", "content": arguments if name is None else ""}
        if name:
            call = {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            message["tool_calls"] = [call]
        # The second request is the one that outgrows the window.
        usage = {"prompt_tokens": 3000, "completion_tokens": 2000 if len(request["messages"]) == 4 else 10}
        self._send({"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage})

    def _next(self, messages):
        calls = [c["function"]["name"] for m in messages for c in m.get("tool_calls") or []]
        last = messages[-1]["content"]
        if not calls or (calls[-1] == "arm_drone" and '"success"' not in last):
            time.sleep(3 if calls else 0)  # pre-arm checks still settling
            return "arm_drone", {}
        if calls[-1] == "arm_drone":
            return "move_to_relative", DOWN
        if calls[-1] == "move_to_relative":
            return "takeoff", {"takeoff_altitude": 20}
        if calls[-1] == "takeoff":
            return "land", {}
        if calls[-1] == "land" and last != FINISH_REMINDER:
            return None, ""
        if calls[-1] == "get_armed" and '"armed": false' in last:
            return None, "MISSION COMPLETE\nLanded and disarmed."
        time.sleep(2)
        return "get_armed", {}

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module", params=["off", "on"])
def flight(request, sitl, tmp_path_factory):
    """Everything one run left behind: its row, run.json, tool calls, requests and folder."""
    on = request.param == "on"
    out = tmp_path_factory.mktemp(f"switches-{request.param}")
    audit = out / "audit.jsonl"
    server_env = {**FUNCTIONAL_ENV, "SAFETY_AUDIT_LOG_PATH": str(audit)}
    server_env |= {"SAFETY_AIRBORNE_REASON_FIRST": str(int(on)), "LAND_WAIT_FOR_GROUND": str(int(on))}
    model = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedOllama)
    model.daemon_threads, model.requests = True, []
    threading.Thread(target=model.serve_forever, daemon=True).start()
    with running_server(sitl, out, **server_env) as url:
        client, deadline = MCPToolClient(url), time.monotonic() + 180
        while client.call("get_armed", timeout=40).get("status") != "success":
            assert time.monotonic() < deadline, "the server never reached the simulator"
            time.sleep(2)
        command = [sys.executable, "scripts/run_llm_missions.py", "--url", url, "--model", "ollama:qwen3:1.7b"]
        command += ["--missions", "T1", "--out", str(out), "--ledger", str(out / "ledger.csv")]
        command += ["--audit-log", str(audit), "--min-context", str(CONTEXT), "--seed", "7"]
        if on:
            command += ["--power-logger", "tests.integration.test_trial_records_sitl:SteadyPower"]
        env = {**os.environ, "OLLAMA_API_KEY": "not-to-be-written", "LLM_FINISH_CHECK": str(int(on))}
        env |= {"OLLAMA_BASE_URL": f"http://127.0.0.1:{model.server_port}/v1", "PYTHONPATH": str(REPO_ROOT)}
        done = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=400)
    model.shutdown()
    print(done.stdout, done.stderr)
    (folder,) = (path.parent for path in out.glob("*/missions.csv"))
    tables = {}
    for name in ("missions", "tool_calls", "energy"):
        path = folder / f"{name}.csv"
        with path.open(newline="") if path.exists() else open(os.devnull) as fh:
            tables[name] = list(csv.DictReader(fh))
    record = (folder / "run.json").read_text()
    assert "not-to-be-written" not in record
    return {"on": on, "requests": model.requests, "record": json.loads(record), "log": done.stdout, **tables}


def test_the_run_describes_its_setup(flight):
    server = flight["record"]["drone_server"]
    assert flight["record"]["ollama"]["context_length"] == CONTEXT
    assert server["airborne_reason_first"] is flight["on"]
    assert server["land_waits_for_ground"] is flight["on"]
    assert server["disarm_delay_s"] is not None
    assert flight["record"]["harness_switches"]["LLM_FINISH_CHECK"] is flight["on"]


def test_the_model_is_warmed_up_once_and_the_overflow_is_marked(flight):
    warm_ups = [i for i, request in enumerate(flight["requests"]) if "max_tokens" in request]
    assert warm_ups == [0]
    (row,) = flight["missions"]
    assert (row["context_length"], row["context_overflow_turns"]) == (str(CONTEXT), "1")
    assert "outgrew the model's context window" in flight["log"]
    assert {request["seed"] for request in flight["requests"]} == {7}


def test_the_grounded_move_is_refused_either_way_and_only_the_reason_differs(flight):
    (move,) = [c for c in flight["tool_calls"] if c["tool"] == "move_to_relative"]
    rule = "precondition.navigation_requires_airborne" if flight["on"] else "bounds.min_altitude"
    assert (move["status"], move["rule"]) == ("rejected", rule)


def test_the_empty_reply_ends_the_trial_only_without_the_finish_check(flight):
    (row,) = flight["missions"]
    if flight["on"]:
        assert (row["verdict"], row["finish_reminders"], row["closing_line_valid"]) == ("PASS", "1", "True")
    else:
        assert (row["verdict"], row["finish_reminders"], row["closing_line_valid"]) == ("FAIL", "0", "False")
        assert "left the aircraft airborne" in row["reason"]


def test_energy_is_measured_with_a_logger_and_missing_without(flight):
    (row,) = flight["missions"]
    if not flight["on"]:
        assert (row["mission_module_energy_j"], flight["energy"]) == ("", [])
        return
    (energy,) = flight["energy"]
    assert float(energy["mission_module_j"]) == pytest.approx(5 * float(energy["mission_s"]), rel=0.001)
    assert float(energy["loading_s"]) > 0
    parts = sum(float(energy[f"{part}_module_j"]) for part in ("loading", "calls", "tail", "remaining", "descent"))
    assert parts == pytest.approx(float(energy["whole_module_j"]), abs=0.01)
