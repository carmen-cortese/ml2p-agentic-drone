"""Stop the LLM harness by hand while a simulated aircraft is really in the air.

The harness runs as its own process, exactly as an operator runs it. The "model"
is a local HTTP server that arms, takes off, and then never answers again - a
model stuck thinking with the aircraft at altitude - until real signals are sent.
"""

import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.integration.conftest import REPO_ROOT

pytestmark = pytest.mark.sitl


class StuckModel(BaseHTTPRequestHandler):
    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        asked = [c["function"]["name"] for m in messages for c in m.get("tool_calls") or []]
        worked = messages[-1]["role"] == "tool" and '"success"' in messages[-1]["content"]
        if asked and asked[-1] == "takeoff":
            time.sleep(600)
            return
        name, arguments = ("takeoff", {"takeoff_altitude": 10}) if asked and worked else ("arm_drone", {})
        if asked and not worked:
            time.sleep(3)  # pre-arm checks still settling
        call = {"id": f"c{len(asked)}", "type": "function"}
        call["function"] = {"name": name, "arguments": json.dumps(arguments)}
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        usage = {"prompt_tokens": 1, "completion_tokens": 1}
        body = json.dumps({"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": usage}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Harness:
    def __init__(self, url: str, out: Path):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StuckModel)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OLLAMA_API_KEY": "x"}
        env["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{self.server.server_port}/v1"
        command = [sys.executable, "scripts/run_llm_missions.py", "--url", url, "--model", "ollama:qwen3:1.7b"]
        command += ["--missions", "T1", "--trials", "3", "--out", str(out), "--ledger", str(out / "ledger.csv")]
        self.out = out
        self.lines: list[str] = []
        self.process = subprocess.Popen(
            command, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.append(line)

    def wait_for(self, text: str, count: int = 1, timeout_s: float = 150.0):
        deadline = time.monotonic() + timeout_s
        while sum(text in line for line in self.lines) < count:
            assert self.process.poll() is None and time.monotonic() < deadline, "".join(self.lines)
            time.sleep(0.2)

    def rows(self) -> list[dict]:
        (path,) = self.out.glob("*/missions.csv")
        with path.open(newline="") as fh:
            return list(csv.DictReader(fh))

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.server.shutdown()


@pytest.fixture
def harness(droneserver_url, drone_tools, tmp_path):
    h = Harness(droneserver_url, tmp_path)
    yield h
    h.close()


def _is_flying(drone_tools) -> bool:
    return drone_tools.call("get_armed", timeout=40)["armed"] and drone_tools.call("get_in_air", timeout=40)["in_air"]


def test_ctrl_c_in_the_air_lands_and_goes_on_and_a_second_one_ends_the_run(harness, drone_tools):
    harness.wait_for("call takeoff(")
    assert _is_flying(drone_tools)
    harness.process.send_signal(signal.SIGINT)
    harness.wait_for("STOPPED T1 trial 1/3")
    assert len(harness.rows()) == 1, "the row is written as the trial finishes"

    harness.wait_for("call takeoff(", count=2)
    harness.process.send_signal(signal.SIGINT)
    time.sleep(4)  # the harness is now waiting for the landing
    assert _is_flying(drone_tools), "the second press has to arrive during the descent"
    harness.process.send_signal(signal.SIGINT)
    assert harness.process.wait(timeout=150) == 6, "".join(harness.lines)

    assert drone_tools.call("get_armed", timeout=40)["armed"] is False
    rows = harness.rows()
    assert [r["verdict"] for r in rows] == ["STOPPED", "STOPPED"]
    assert all(r["harness_intervened"] == "harness landed and disarmed the aircraft" for r in rows)
    assert all(int(r["tool_calls"]) >= 2 for r in rows)


def test_sigterm_in_the_air_lands_saves_and_ends_the_run(harness, drone_tools):
    harness.wait_for("call takeoff(")
    assert _is_flying(drone_tools)
    harness.process.send_signal(signal.SIGTERM)
    assert harness.process.wait(timeout=150) == 6, "".join(harness.lines)
    assert drone_tools.call("get_armed", timeout=40)["armed"] is False
    (row,) = harness.rows()
    assert (row["verdict"], row["stop_reason"]) == ("STOPPED", "stopped by hand (SIGTERM)")
