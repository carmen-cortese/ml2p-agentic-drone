"""The context check and the warm-up, against a small HTTP server that speaks like Ollama."""

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from droneserver.llm import providers, runner
from droneserver.llm.agent import AgentRun, TurnRecord
from droneserver.llm.ollama import ContextTooSmall, ollama_server
from droneserver.llm.providers import OpenAICompatibleSession, ToolSpec, open_session, resolve_model
from tests.test_stop_by_hand import ScriptedModel, _turn, suite  # noqa: F401 - suite is a fixture

TOOLS = [ToolSpec("takeoff", "take off", {"type": "object", "properties": {}})]
SHOW = {
    "details": {"quantization_level": "Q4_K_M", "parameter_size": "2.0B"},
    "parameters": 'num_ctx    16384\ntemperature    0.6\nstop    "<|im_end|>"',
}


@pytest.fixture
def ollama(monkeypatch):
    """A fake Ollama. Set ``answers[path]`` to change what it says; ``chats`` is what it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body=None):
            if self.path.endswith("/chat/completions"):
                server.chats.append(body)
            answer = server.answers.get(self.path)
            self.send_response(200 if answer is not None else 404)
            self.end_headers()
            self.wfile.write(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

        def do_GET(self):
            self._reply()

        def do_POST(self):
            self._reply(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.chats = []
    server.answers = {
        "/api/ps": {"models": [{"name": "qwen3:1.7b", "context_length": 4096, "digest": "abc"}]},
        "/api/show": SHOW,
        "/api/version": {"version": "0.9.9"},
        "/v1/chat/completions": {"choices": [{"message": {"role": "assistant", "content": "x"}}]},
    }
    threading.Thread(target=server.serve_forever, daemon=True).start()
    spec = providers.PROVIDERS["ollama"]
    monkeypatch.setitem(
        providers.PROVIDERS,
        "ollama",
        type(spec)("ollama", "openai", f"http://127.0.0.1:{server.server_port}/v1", "OLLAMA_API_KEY"),
    )
    monkeypatch.setenv("OLLAMA_API_KEY", "x")
    yield server
    server.shutdown()


async def test_what_is_loaded_is_read_from_ollama(ollama):
    server = ollama_server(resolve_model("ollama:qwen3:1.7b"))
    assert await server.context_length() == 4096
    assert await server.describe() == {
        "version": "0.9.9",
        "digest": "abc",
        "quantization": "Q4_K_M",
        "parameter_size": "2.0B",
        "decoding_defaults": {"num_ctx": "16384", "temperature": "0.6"},
    }


@pytest.mark.parametrize(
    "answer",
    [
        None,
        b"not json",
        [],
        {"models": []},
        {"models": [{"name": "another:model", "context_length": 4096}]},
        {"models": [{"name": "qwen3:1.7b"}]},
        {"models": [{"name": "qwen3:1.7b", "context_length": "lots"}]},
    ],
)
async def test_an_answer_that_does_not_say_is_unknown(ollama, answer):
    ollama.answers["/api/ps"] = answer
    assert await ollama_server(resolve_model("ollama:qwen3:1.7b")).context_length() is None


async def test_the_warm_up_shares_the_prompt_and_leaves_the_conversation_alone(ollama):
    session = open_session("ollama:qwen3:1.7b", temperature=0.5)
    session.start("the system prompt", "the mission")
    before = json.dumps(session._body(TOOLS))
    await session.warm_up("the system prompt", TOOLS)
    assert json.dumps(session._body(TOOLS)) == before, "the mission's own request must not change"
    (sent,) = ollama.chats
    first = json.loads(before)
    assert (sent["tools"], sent["messages"][0], sent["temperature"]) == (first["tools"], first["messages"][0], 0.5)
    assert sent["max_tokens"] == 1
    assert "the mission" not in json.dumps(sent)
    await session.aclose()


def _run(*tokens, context_length) -> AgentRun:
    turns = [
        TurnRecord(i, 1.0, 0.0, 1, input_tokens, 0, output_tokens, 0, "stop", "")
        for i, (input_tokens, output_tokens) in enumerate(tokens, start=1)
    ]
    return AgentRun(turns=turns, context_length=context_length)


def test_turns_that_outgrew_the_window_are_marked():
    run = _run((2500, 1700), (2520, 300), (3000, 1096), (3000, 1097), context_length=4096)
    assert run.context_overflow_turns == [1, 4]
    assert _run((9000, 9000), context_length=None).context_overflow_turns is None


def test_a_prompt_that_got_shorter_is_marked_and_a_missing_count_is_not():
    assert _run((3000, 1), (2500, 1), (2600, 1), (0, 1), context_length=None).prompt_shrank_turns == [2]


class OllamaModel(ScriptedModel, OpenAICompatibleSession):
    """A scripted model that the runner takes for an Ollama session."""

    provider = "ollama"
    warmed = 0

    async def warm_up(self, system_prompt, tools):
        type(self).warmed += 1

    messages = None  # the scripted list, not the session's property


@pytest.fixture
def fly(suite, ollama, monkeypatch):  # noqa: F811
    async def _fly(trials=1, **config):
        def script():
            big = _turn("no_such_tool")
            big.input_tokens, big.output_tokens = 3000, 2000
            return [big, _turn(text="MISSION COMPLETE")]

        log: list[str] = []
        monkeypatch.setattr(OllamaModel, "warmed", 0)
        monkeypatch.setattr("tests.test_stop_by_hand.ScriptedModel", OllamaModel)
        cfg, results = await suite(
            [script() for _ in range(trials)], log=log.append, model_spec="ollama:qwen3:1.7b", **config
        )
        with (cfg.out_dir / "missions.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        return rows, json.loads((cfg.out_dir / "run.json").read_text()), "\n".join(log)

    return _fly


async def test_a_run_reports_the_window_and_marks_the_overflow_without_judging_it(fly, ollama):
    rows, record, log = await fly(trials=2)
    assert record["ollama"]["context_length"] == 4096
    assert record["ollama"]["quantization"] == "Q4_K_M"
    assert [(r["context_length"], r["context_overflow_turns"]) for r in rows] == [("4096", "1")] * 2
    assert "turns 1 outgrew" in log
    ollama.answers["/api/ps"]["models"][0]["context_length"] = 16384
    clean, _, _ = await fly()
    assert clean[0]["context_overflow_turns"] == "0"
    same = ("verdict", "reason", "turns", "stop_reason", "evidence")
    assert [clean[0][k] for k in same] == [rows[0][k] for k in same], "marking must not change the result"


async def test_every_trial_is_warmed_up_unless_told_not_to(fly):
    await fly(trials=2)
    assert OllamaModel.warmed == 2
    await fly(warm_up=False)
    assert OllamaModel.warmed == 0


async def test_a_window_smaller_than_asked_for_refuses_before_anything_flies(fly):
    with pytest.raises(ContextTooSmall, match="OLLAMA_CONTEXT_LENGTH=16384"):
        await fly(min_context=16384)


async def test_an_unknown_window_warns_and_flies(fly, ollama):
    ollama.answers.clear()
    rows, record, log = await fly(min_context=16384)
    assert (rows[0]["context_length"], rows[0]["context_overflow_turns"]) == ("", "")
    assert record["ollama"]["context_length"] is None
    assert "--min-context 16384 was not checked" in log


async def test_another_provider_is_unknown_and_not_warmed_up(suite):  # noqa: F811
    log: list[str] = []
    cfg, _ = await suite([[_turn(text="MISSION COMPLETE")]], log=log.append)
    assert json.loads((cfg.out_dir / "run.json").read_text())["ollama"] is None
    assert any("can only be read from Ollama" in line for line in log)


async def test_a_failed_warm_up_does_not_stop_the_trial(ollama):
    ollama.answers["/v1/chat/completions"] = None
    session, log = open_session("ollama:qwen3:1.7b"), []
    config = runner.SuiteConfig(url="", api_key="", model_spec="ollama:qwen3:1.7b", missions=[])
    assert await runner._warm_up(config, session, "prompt", TOOLS, log.append) is None
    assert "the warm-up request failed" in log[0]
    await session.aclose()
