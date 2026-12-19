"""The RUL training target: true remaining life, capped at a maximum.

Early in an engine's life the sensors carry no signal about when it will fail (Heimes, 2008), so
the training target is min(RUL, cap). The cap is a setting chosen on validation engines. It is
applied to training targets only: models are always scored against the uncapped true RUL.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def cap_rul(rul: ArrayLike, cap: int | None) -> np.ndarray:
    """Return min(rul, cap) for each value; cap None means no cap (a checked copy).

    cap must be a positive whole number or None.
    """
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, int | np.integer) or cap <= 0
    ):
        raise ValueError(f"cap must be a positive whole number or None, got {cap!r}.")
    values = np.asarray(rul)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("rul must be a non-empty one-dimensional array.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("rul values must be finite and non-negative.")
    return values.copy() if cap is None else np.minimum(values, cap)
