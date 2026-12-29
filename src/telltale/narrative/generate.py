"""Narrate points: build each request from its evidence and ask a (cached) client."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from telltale.narrative.candidates import GENERATION_OPTIONS, THINK
from telltale.narrative.llm import CachedClient, LlmResponse
from telltale.narrative.points import Point
from telltale.narrative.prompt import build_request


def narrate_points(
    client: CachedClient,
    model: str,
    evidence: Mapping[Point, Mapping[str, Any]],
    on_done: Callable[[Point, LlmResponse], None] | None = None,
) -> dict[Point, LlmResponse]:
    """One narrative per point, in order, with the fixed generation options.

    A miss with no live client raises CacheMiss; an unavailable server raises LlmUnavailable.
    """
    out: dict[Point, LlmResponse] = {}
    for point, ev in evidence.items():
        response = client.generate(build_request(ev, model, GENERATION_OPTIONS, THINK))
        out[point] = response
        if on_done is not None:
            on_done(point, response)
    return out
