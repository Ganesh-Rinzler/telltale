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

# SHA-256 of checker.py with LF line ends
FROZEN_SHA256 = "9dccb482c24f77ad925376176107b4e3b16e93b1d01b45086047b1f23dfb9f50"


# Round 2 (TAT-89): the checker changes in place until it is frozen again in TAT-92. S2 (TAT-91)
# made the one change the new evidence needs (the anomaly evidence has no top_sensors). The strict
# xfail means: it must fail now, and if the hash ever matches again this test turns red, so the
# marker cannot be forgotten. TAT-92 replaces FROZEN_SHA256 with the round-2 hash and removes it.
# The round-1 hash above is what the tag stage4-narratives-r1 pins.
@pytest.mark.xfail(strict=True, reason="checker.py changes in round 2 until the freeze in TAT-92")
def test_checker_py_is_the_frozen_one() -> None:
    data = Path(checker.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == FROZEN_SHA256, (
        "checker.py changed after the freeze: record the change (decisions.md, plan) and "
        "update FROZEN_SHA256 in the same commit; a labelled sample made with the old checker "
        "is no longer valid."
    )
