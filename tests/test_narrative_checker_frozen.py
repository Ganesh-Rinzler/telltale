"""The narrative checker is frozen (end of TAT-86, 28 Dec 2026).

The labelled sample of TAT-87 is only meaningful for the checker that judged it. Any change to
checker.py is a recorded change: it needs a row in docs/decisions.md, a new version in the plan,
and invalidates a labelled sample drawn with the old checker. To make a deliberate change, edit
the pinned hash below in the same commit and say why in the commit message.
"""

import hashlib
from pathlib import Path

import pytest

import telltale.narrative.checker as checker

# SHA-256 of checker.py with LF line ends. None while round 2's checker is still being developed
# (TAT-92: written, run once over the development narratives, one fix round); the freeze commit
# sets it, which also ends the expected failure below. Round 1's pin (sha256 9dccb482c24f...) is
# what the tag stage4-narratives-r1 holds.
FROZEN_SHA256: str | None = "70a6378fc88545563db0e6ae92eaffc9a4e2a78fcb5c7ec6f9c40e7f4e80b70f"

ROUND_2_RULE_IDS = (
    "form", "number", "unit", "sign", "name", "statistic", "direction", "unlisted", "base",
    "unsupported", "side", "kind",
)  # fmt: skip


def test_checker_py_defines_the_twelve_round_2_rules() -> None:
    assert checker.RULE_IDS == ROUND_2_RULE_IDS


# Strict: while FROZEN_SHA256 is None this must fail (and shows as an expected failure); once it is
# set, the condition is false and the test is a normal pin. If the hash ever matches a None, the
# strict marker turns the run red, so the marker cannot be forgotten.
@pytest.mark.xfail(FROZEN_SHA256 is None, strict=True, reason="round-2 checker not frozen yet")
def test_checker_py_is_the_frozen_one() -> None:
    data = Path(checker.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == FROZEN_SHA256, (
        "checker.py changed after the freeze: record the change (decisions.md, plan) and "
        "update FROZEN_SHA256 in the same commit; a labelled sample made with the old checker "
        "is no longer valid."
    )
