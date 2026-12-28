"""The LLM interface and cache, against a fake Ollama (a tiny local HTTP server): no real model."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from telltale.narrative import llm
from telltale.narrative.llm import (
    CachedClient,
    CacheMiss,
    DigestMismatch,
    LlmRequest,
    LlmUnavailable,
    OllamaClient,
    ResponseCache,
)

DIGEST = "a" * 64
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


class FakeOllama:
    """Plays the three endpoints; counts calls; can be told to misbehave."""

    def __init__(self):
        self.calls: list[tuple[str, dict | None]] = []
        self.digest = DIGEST
        self.text = "The model is working."
        self.status = 200
        self.raw: bytes | None = None
        self.pulled = [MODEL]
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload: bytes, status: int = 200):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _handle(self, body):
                owner.calls.append((self.path, body))
                if owner.status != 200:
                    return self._send(b"{}", owner.status)
                if owner.raw is not None:
                    return self._send(owner.raw)
                if self.path == "/api/version":
                    return self._send(json.dumps({"version": "0.99.0"}).encode())
                if self.path == "/api/tags":
                    models = [
                        {"name": m, "digest": owner.digest, "size": 2_500_000_000}
                        for m in owner.pulled
                    ]
                    return self._send(json.dumps({"models": models}).encode())
                reply = {
                    "message": {"role": "assistant", "content": owner.text},
                    "done_reason": "stop",
                }
                return self._send(json.dumps(reply).encode())

            def do_GET(self):
                self._handle(None)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self._handle(json.loads(self.rfile.read(length)))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def chats(self) -> list[dict]:
        return [body for path, body in self.calls if path == "/api/chat"]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    server = FakeOllama()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv(llm.FORBIDDEN_ENV, raising=False)


def make_request(**changes) -> LlmRequest:
    base = {
        "system": "Be brief.",
        "prompt": '{"score": 0.4}',
        "model": MODEL,
        "options": {"temperature": 0, "seed": 2026},
    }
    return LlmRequest(**{**base, **changes})


# --- the Ollama client ---


def test_a_request_is_sent_as_ollama_expects_and_the_answer_is_parsed(fake):
    reply = OllamaClient(fake.url).generate(make_request())
    (body,) = fake.chats()
    assert body["model"] == MODEL and body["stream"] is False
    assert body["options"] == {"temperature": 0, "seed": 2026}
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": '{"score": 0.4}'},
    ]
    assert "think" not in body
    assert reply.text == "The model is working." and reply.finish_reason == "stop"
    assert reply.digest == DIGEST and reply.provider == "ollama"
    assert reply.provider_version == "0.99.0" and reply.cache_hit is False
    assert reply.created_utc.endswith("+00:00")


def test_think_is_sent_only_when_set(fake):
    OllamaClient(fake.url).generate(make_request(think=False))
    assert fake.chats()[0]["think"] is False


def test_the_digest_comes_from_the_model_list_and_a_missing_model_is_unavailable(fake):
    client = OllamaClient(fake.url)
    assert client.digest(MODEL) == DIGEST
    with pytest.raises(LlmUnavailable, match="not pulled"):
        client.digest("nope:1b")
    assert [m["name"] for m in client.models()] == [MODEL]


@pytest.mark.parametrize("status", [404, 500])
def test_an_http_error_is_unavailable(fake, status):
    fake.status = status
    with pytest.raises(LlmUnavailable, match=str(status)):
        OllamaClient(fake.url).generate(make_request())


def test_something_that_is_not_json_is_unavailable(fake):
    fake.raw = b"<html>nope</html>"
    with pytest.raises(LlmUnavailable, match="not JSON"):
        OllamaClient(fake.url).generate(make_request())


def test_nothing_listening_is_unavailable():
    with pytest.raises(LlmUnavailable, match="not reachable"):
        OllamaClient("http://127.0.0.1:9", timeout=2.0).generate(make_request())


def test_a_slow_server_times_out_as_unavailable():
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)  # accepts the connection and never answers
    try:
        client = OllamaClient(f"http://127.0.0.1:{sock.getsockname()[1]}", timeout=0.5)
        with pytest.raises(LlmUnavailable):
            client.version()
    finally:
        sock.close()


@pytest.mark.parametrize(
    "url",
    ["http://example.com:11434", "http://192.168.1.5:11434", "http://10.0.0.2", "ftp://127.0.0.1"],
)
def test_a_server_that_is_not_on_this_machine_is_refused(url):
    with pytest.raises(ValueError, match="this machine"):
        OllamaClient(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
        "http://[::1]:11434",
        "http://host.docker.internal:11434",
    ],
)
def test_loopback_and_the_docker_host_are_accepted(url):
    assert OllamaClient(url).base_url == url


def test_the_anthropic_key_in_the_environment_refuses_to_run(monkeypatch, fake):
    monkeypatch.setenv(llm.FORBIDDEN_ENV, "x")
    with pytest.raises(RuntimeError, match="not used"):
        OllamaClient(fake.url)
    assert fake.calls == []


def test_no_network_provider_is_imported_anywhere():
    root = Path(__file__).resolve().parents[1]
    banned = ("import anthropic", "from anthropic", "import openai", "from openai")
    for folder in ("src", "services"):
        for path in (root / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert not any(b in text for b in banned), path


# --- the key ---


def test_the_key_changes_with_each_part_of_the_request():
    base = make_request().key()
    changed = [
        make_request(model="gemma3:4b-it-q4_K_M"),
        make_request(system="Be longer."),
        make_request(prompt='{"score": 0.5}'),
        make_request(options={"temperature": 0.7, "seed": 2026}),
        make_request(options={"temperature": 0, "seed": 7}),
        make_request(think=False),
    ]
    keys = {r.key() for r in changed}
    assert base not in keys and len(keys) == len(changed)


def test_the_key_does_not_depend_on_option_order_and_is_stable():
    a = make_request(options={"temperature": 0, "seed": 2026}).key()
    b = make_request(options={"seed": 2026, "temperature": 0}).key()
    assert a == b and len(a) == 64
    assert a == make_request().key()


# --- the cache ---


def test_a_hit_does_not_touch_the_server_and_a_miss_stores_the_answer(fake, tmp_path):
    cache = ResponseCache(tmp_path / "c.jsonl")
    client = CachedClient(OllamaClient(fake.url), cache, expected_digest=DIGEST)
    first = client.generate(make_request())
    n_calls = len(fake.calls)
    second = client.generate(make_request())
    assert len(fake.calls) == n_calls  # no server call at all on the hit
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert second.text == first.text and second.digest == DIGEST
    assert len(fake.chats()) == 1 and len(cache) == 1


def test_an_entry_records_request_model_digest_version_and_date(fake, tmp_path):
    path = tmp_path / "c.jsonl"
    CachedClient(OllamaClient(fake.url), ResponseCache(path)).generate(make_request())
    (line,) = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(line)
    assert entry["key"] == make_request().key()
    assert entry["request"] == {
        "provider": "ollama",
        "model": MODEL,
        "options": {"temperature": 0, "seed": 2026},
        "think": None,
        "system": "Be brief.",
        "prompt": '{"score": 0.4}',
    }
    r = entry["response"]
    assert r["model"] == MODEL and r["digest"] == DIGEST and r["provider_version"] == "0.99.0"
    assert r["created_utc"] and "cache_hit" not in r


def test_the_cache_survives_a_new_process_and_replays_without_a_client(fake, tmp_path):
    path = tmp_path / "c.jsonl"
    CachedClient(OllamaClient(fake.url), ResponseCache(path)).generate(make_request())
    fake.close()  # no server any more
    replay = CachedClient(None, ResponseCache(path), expected_digest=DIGEST)
    assert replay.generate(make_request()).cache_hit is True


def test_a_miss_in_replay_mode_names_what_to_run(tmp_path):
    replay = CachedClient(
        None, ResponseCache(tmp_path / "c.jsonl"), miss_hint="run narrate_eval.py"
    )
    with pytest.raises(CacheMiss, match="narrate_eval.py"):
        replay.generate(make_request())


def test_a_changed_request_is_a_miss(fake, tmp_path):
    cache = ResponseCache(tmp_path / "c.jsonl")
    CachedClient(OllamaClient(fake.url), cache).generate(make_request())
    replay = CachedClient(None, cache)
    with pytest.raises(CacheMiss):
        replay.generate(make_request(options={"temperature": 0, "seed": 1}))


def test_other_weights_are_refused_live_and_in_replay(fake, tmp_path):
    cache = ResponseCache(tmp_path / "c.jsonl")
    fake.digest = "b" * 64
    with pytest.raises(DigestMismatch):  # live answer from other weights: not cached either
        CachedClient(OllamaClient(fake.url), cache, expected_digest=DIGEST).generate(make_request())
    assert len(cache) == 0
    CachedClient(OllamaClient(fake.url), cache).generate(make_request())  # unpinned: stored
    with pytest.raises(DigestMismatch):
        CachedClient(None, cache, expected_digest=DIGEST).generate(make_request())


def test_a_last_line_cut_off_mid_write_is_ignored_and_dropped_on_the_next_write(fake, tmp_path):
    path = tmp_path / "c.jsonl"
    client = CachedClient(OllamaClient(fake.url), ResponseCache(path))
    client.generate(make_request())
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "abc", "requ')  # a crash in the middle of a write
    cache = ResponseCache(path)
    assert len(cache) == 1
    CachedClient(OllamaClient(fake.url), cache).generate(make_request(prompt="another"))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all(json.loads(line) for line in lines)


def test_a_broken_line_in_the_middle_is_an_error(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "a"}\nnot json\n{"key": "b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        len(ResponseCache(path))


def test_the_file_is_append_only(fake, tmp_path):
    path = tmp_path / "c.jsonl"
    client = CachedClient(OllamaClient(fake.url), ResponseCache(path))
    client.generate(make_request())
    before = path.read_bytes()
    client.generate(make_request(prompt="two"))
    assert path.read_bytes().startswith(before)
