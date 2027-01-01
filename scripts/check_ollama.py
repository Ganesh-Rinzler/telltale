"""Is a local Ollama server answering, and which models are pulled (name, digest, size)?

Usage:
    uv run python scripts/check_ollama.py [--url http://127.0.0.1:11434] [--model TAG ...]

Talks to the server on this machine only (the URL must be loopback). With --model it also makes
one tiny request per tag (not cached) and prints the answer and the time, so you can see that the
model loads on your GPU. Sends no data from this project. Numbers printed are unreproduced.
"""

from __future__ import annotations

import argparse
import sys

from telltale.narrative.llm import DEFAULT_URL, LlmRequest, LlmUnavailable, OllamaClient


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        client = OllamaClient(args.url, timeout=300.0)
        print(f"Ollama {client.version()} at {client.base_url}")
        models = client.models()
        for m in models:
            print(f"  {m['name']:<42} {str(m['digest'])[:12]}  {(m['size'] or 0) / 1e9:5.2f} GB")
        if not models:
            print("  no models pulled yet (ollama pull <tag>)")
        for tag in args.model:
            reply = client.generate(
                LlmRequest(
                    system="Answer in one short sentence.",
                    prompt="Say that the model is working.",
                    model=tag,
                    options={"temperature": 0, "seed": 2026, "num_predict": 40},
                )
            )
            print(f"{tag}: {reply.text.strip()!r} ({reply.seconds:.1f} s, {reply.finish_reason})")
    except (LlmUnavailable, RuntimeError, ValueError) as problem:
        print(f"PROBLEM: {problem}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
