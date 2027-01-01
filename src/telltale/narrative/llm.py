"""A provider-agnostic LLM interface, a local Ollama client and an append-only response cache.

Decided 2026-12-28 (TAT-83): local Ollama only; never the Anthropic API (ANTHROPIC_API_KEY must
not be set); only public data is sent; every response is cached, keyed by everything that can
change the answer, with model name, model digest, Ollama version and date recorded.

Pieces:
  LlmRequest / LlmResponse   plain data
  LlmClient                  the interface: generate(request) -> LlmResponse
  OllamaClient               Ollama's REST API over the standard library (no new dependency)
  ResponseCache              one JSON object per line, append only
  CachedClient               cache in front of a client; with no client it is replay mode, where
                             a miss is an error, so an evaluation reproduces without Ollama

Cache key: SHA-256 of the canonical JSON of provider, model, options, think, system and prompt.
The model digest is not in the key (a replay has no server to ask) but is stored in every entry,
and a pinned digest makes both a live call and a replay refuse entries from other weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib import error, request
from urllib.parse import urlparse

PROVIDER = "ollama"
DEFAULT_URL = "http://127.0.0.1:11434"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1", "host.docker.internal")
FORBIDDEN_ENV = "ANTHROPIC_API_KEY"
DEFAULT_TIMEOUT = 120.0


class LlmUnavailable(RuntimeError):
    """The model could not answer: no server, a timeout, an HTTP error, a model not pulled."""


class DigestMismatch(LlmUnavailable):
    """The model's weights are not the pinned ones (live answer or cache entry)."""


class CacheMiss(LookupError):
    """Replay mode, and the request is not in the cache."""


@dataclass(frozen=True)
class LlmRequest:
    system: str
    prompt: str
    model: str
    options: Mapping[str, Any] = field(default_factory=dict)  # temperature, seed, num_predict, ...
    think: bool | None = None  # only sent when set (models with a thinking mode)

    def key(self, provider: str = PROVIDER) -> str:
        """The cache key: a hash of everything in the request that can change the answer."""
        canonical = json.dumps(
            {
                "provider": provider,
                "model": self.model,
                "options": dict(self.options),
                "think": self.think,
                "system": self.system,
                "prompt": self.prompt,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LlmResponse:
    text: str
    model: str
    digest: str  # of the weights that answered
    provider: str
    provider_version: str
    finish_reason: str  # "stop" or "length" (cut off by num_predict), or "unknown"
    created_utc: str  # ISO 8601, when the answer was generated
    seconds: float  # informational only
    cache_hit: bool = False  # set by the cache, never stored


class LlmClient(Protocol):
    def generate(self, request: LlmRequest) -> LlmResponse: ...


# --- Ollama ---


def check_environment(env: Mapping[str, str] | None = None) -> None:
    """Refuse to run if ANTHROPIC_API_KEY is set (the Anthropic API is never used here)."""
    if (env if env is not None else os.environ).get(FORBIDDEN_ENV):
        raise RuntimeError(f"{FORBIDDEN_ENV} is set. The Anthropic API is not used; unset it.")


def check_base_url(url: str) -> str:
    """The URL if its host is this machine (or the Docker host name), else ValueError."""
    host = urlparse(url).hostname
    if urlparse(url).scheme not in ("http", "https") or host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"The LLM server must be on this machine ({', '.join(LOOPBACK_HOSTS)}); got {host!r}."
        )
    return url.rstrip("/")


class OllamaClient:
    """Ollama's REST API (/api/chat, /api/tags, /api/version) over the standard library."""

    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = DEFAULT_TIMEOUT):
        check_environment()
        self.base_url = check_base_url(base_url)
        self.timeout = timeout
        self._digests: dict[str, str] = {}
        self._version: str | None = None

    def _call(self, path: str, body: Mapping[str, Any] | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        http = request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with request.urlopen(http, timeout=self.timeout) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except error.HTTPError as problem:
            raise LlmUnavailable(f"Ollama answered HTTP {problem.code} for {path}") from None
        except (error.URLError, OSError, TimeoutError) as problem:
            raise LlmUnavailable(f"Ollama is not reachable at {self.base_url}: {problem}") from None
        except ValueError:
            raise LlmUnavailable(f"Ollama sent something that is not JSON for {path}") from None

    def version(self) -> str:
        if self._version is None:
            self._version = str(self._call("/api/version").get("version", "unknown"))
        return self._version

    def models(self) -> list[dict[str, Any]]:
        """The pulled models: name, digest, size (bytes), as Ollama lists them."""
        listed = self._call("/api/tags").get("models", [])
        return [
            {
                "name": m.get("name") or m.get("model"),
                "digest": m.get("digest"),
                "size": m.get("size"),
            }
            for m in listed
        ]

    def digest(self, model: str) -> str:
        """The digest of a pulled model; LlmUnavailable if it is not pulled."""
        if model not in self._digests:
            found = {m["name"]: m["digest"] for m in self.models()}
            if model not in found or not found[model]:
                raise LlmUnavailable(f"Model {model!r} is not pulled (run: ollama pull {model}).")
            self._digests[model] = found[model]
        return self._digests[model]

    def generate(self, request: LlmRequest) -> LlmResponse:
        digest = self.digest(request.model)
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "stream": False,
            "options": dict(request.options),
        }
        if request.think is not None:
            body["think"] = request.think
        started = time.monotonic()
        reply = self._call("/api/chat", body)
        seconds = time.monotonic() - started
        text = (reply.get("message") or {}).get("content")
        if not isinstance(text, str):
            raise LlmUnavailable("Ollama's answer has no message text")
        return LlmResponse(
            text=text,
            model=request.model,
            digest=digest,
            provider=PROVIDER,
            provider_version=self.version(),
            finish_reason=str(reply.get("done_reason") or "unknown"),
            created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            seconds=round(seconds, 3),
        )


# --- cache ---


class ResponseCache:
    """An append-only file with one JSON object per line: key, request, response."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._entries: dict[str, dict[str, Any]] | None = None

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._entries is None:
            self._entries = {}
            if self.path.exists():
                lines = self.path.read_text(encoding="utf-8").split("\n")
                for number, line in enumerate(lines, start=1):
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        if number == len(lines):  # a last line cut off mid-write: ignored
                            continue
                        raise ValueError(f"{self.path} line {number} is not valid JSON") from None
                    self._entries[entry["key"]] = entry
        return self._entries

    def __len__(self) -> int:
        return len(self._load())

    def get(self, key: str) -> dict[str, Any] | None:
        return self._load().get(key)

    def put(self, key: str, request: LlmRequest, response: LlmResponse) -> None:
        entries = self._load()
        entry = {
            "key": key,
            "request": {
                "provider": response.provider,
                "model": request.model,
                "options": dict(request.options),
                "think": request.think,
                "system": request.system,
                "prompt": request.prompt,
            },
            "response": {k: v for k, v in asdict(response).items() if k != "cache_hit"},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._drop_cut_off_last_line()
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        entries[key] = entry

    def _drop_cut_off_last_line(self) -> None:
        """If the file does not end in a newline its last line was cut off: remove that line."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        data = self.path.read_bytes()
        if not data.endswith(b"\n"):
            self.path.write_bytes(data[: data.rfind(b"\n") + 1])


class CachedClient:
    """A cache in front of a client. With client None it replays: a miss raises CacheMiss.

    expected_digest, if given, is the pinned digest: a live answer from other weights and a
    cached entry made by other weights are both refused (DigestMismatch).
    """

    def __init__(
        self,
        client: LlmClient | None,
        cache: ResponseCache,
        expected_digest: str | None = None,
        miss_hint: str = "run the generating script with Ollama running",
    ):
        self.client, self.cache = client, cache
        self.expected_digest, self.miss_hint = expected_digest, miss_hint

    def _check(self, digest: str) -> None:
        if self.expected_digest and digest != self.expected_digest:
            raise DigestMismatch(
                f"model digest {digest[:12]}... is not the pinned {self.expected_digest[:12]}..."
            )

    def generate(self, request: LlmRequest) -> LlmResponse:
        key = request.key()
        entry = self.cache.get(key)
        if entry is not None:
            response = LlmResponse(**entry["response"], cache_hit=True)
            self._check(response.digest)
            return response
        if self.client is None:
            raise CacheMiss(f"Not in the cache (key {key[:12]}...): {self.miss_hint}.")
        response = self.client.generate(request)
        self._check(response.digest)
        self.cache.put(key, request, response)
        return replace(response, cache_hit=False)
