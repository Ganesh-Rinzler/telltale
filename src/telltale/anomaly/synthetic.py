"""Synthetic anomalies injected into normal rows of VALIDATION files, for controlled tests.

Everything works in the protocol-C-standardized data. Magnitudes are in units of sigma, defined
per sensor as the fitted normal std from the training files (the fixed z-score statistics,
max(std, floor)). Each injection goes into ONE sensor, chosen with the seed.

A validation file is first cut at its first real anomaly row (so no real anomaly is left and every
unmarked row is clean), and skipped if fewer than MIN_SCORED_ROWS scored rows remain. The first
window_rows rows are never changed.

Types (injected rows get label 1, all others 0):
    spike   one row, +m sigma
    shift   +m sigma from the onset to the end of the kept file
    drift   linear ramp over DRIFT_ROWS rows, reaching m sigma on its last row, then back to normal
    burst   Gaussian noise with std m sigma added over BURST_ROWS rows
Nothing here loads files or knows split names; the caller passes validation files only. Results are
reported separately from the real ones and never pooled with them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from telltale.anomaly.prepare import PreparedFile

KINDS = ("spike", "shift", "drift", "burst")
MAGNITUDES = {"spike": (2.0, 4.0, 8.0), "shift": (1.0, 2.0, 4.0), "drift": (1.0, 2.0, 4.0),
              "burst": (1.0, 2.0, 4.0)}  # fmt: skip
DRIFT_ROWS = 50
BURST_ROWS = 20
MIN_SCORED_ROWS = 150
CLEAN_LEAD_ROWS = 10  # clean scored rows kept before an onset
MIN_TAIL_ROWS = 30  # an onset is at least this far from the end
REPEATS = 5


def sigma_from_fixed(std: pd.Series, floor: float) -> pd.Series:
    """Per-sensor sigma: the fitted normal std, floored as the fixed z-score floors it."""
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be positive and finite, got {floor}.")
    return std.clip(lower=floor)


def cut_at_first_anomaly(
    file: PreparedFile, min_scored: int = MIN_SCORED_ROWS
) -> PreparedFile | None:
    """Keep the rows before the first real anomaly; None if too few scored rows remain."""
    standardized, scored, labels = file
    labels = np.asarray(labels)
    hits = np.flatnonzero(labels != 0)
    end = int(hits[0]) if len(hits) else len(labels)
    kept = np.asarray(scored)[:end]
    if int(kept.sum()) < min_scored:
        return None
    return standardized.iloc[:end], kept, labels[:end]


def segment_length(kind: str, rows: int, onset: int) -> int:
    """Number of rows an injection of this kind covers when it starts at onset."""
    if kind == "spike":
        return 1
    if kind == "shift":
        return rows - onset
    if kind == "drift":
        return DRIFT_ROWS
    if kind == "burst":
        return BURST_ROWS
    raise ValueError(f"Unknown kind {kind!r}; expected one of {KINDS}.")


def draw_onset(rows: int, prefix: int, kind: str, rng: np.random.Generator) -> int:
    """A random onset: CLEAN_LEAD_ROWS after the prefix at the earliest, and early enough for the
    segment to fit and leave at least MIN_TAIL_ROWS."""
    length = {"spike": 1, "shift": 1, "drift": DRIFT_ROWS, "burst": BURST_ROWS}[kind]
    first = prefix + CLEAN_LEAD_ROWS
    last = rows - max(length, MIN_TAIL_ROWS)
    if last < first:
        raise ValueError(f"File with {rows} rows is too short to inject a {kind}.")
    return int(rng.integers(first, last + 1))


def inject(
    frame: pd.DataFrame,
    prefix: int,
    kind: str,
    magnitude: float,
    sensor: str,
    onset: int,
    sigma: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a copy with the anomaly added to one sensor, and the mask of injected rows."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}; expected one of {KINDS}.")
    if sensor not in frame.columns:
        raise ValueError(f"Unknown sensor {sensor!r}.")
    if not (np.isfinite(magnitude) and magnitude > 0 and np.isfinite(sigma) and sigma > 0):
        raise ValueError("magnitude and sigma must be positive and finite.")
    rows = len(frame)
    length = segment_length(kind, rows, onset)
    if onset < prefix or onset + length > rows:
        raise ValueError(
            f"Injection at row {onset} (length {length}) must start at or after the "
            f"{prefix}-row prefix and fit inside the {rows} rows."
        )
    if kind == "spike" or kind == "shift":
        added = np.full(length, magnitude * sigma)
    elif kind == "drift":
        added = magnitude * sigma * np.arange(1, length + 1) / length
    else:  # burst
        added = rng.normal(0.0, magnitude * sigma, size=length)
    out = frame.copy()
    column = out.columns.get_loc(sensor)
    out.iloc[onset : onset + length, column] += added
    mask = np.zeros(rows, dtype=bool)
    mask[onset : onset + length] = True
    return out, mask


def injection_rng(seed: int, *keys: int) -> np.random.Generator:
    """A generator that depends only on the seed and the integer keys, not on call order."""
    return np.random.default_rng([seed, *keys])


@dataclass(frozen=True)
class CellSummary:
    """One detector on one (type, magnitude) cell, over all its injections."""

    n_injections: int
    ap: float  # injected rows vs clean rows, threshold-free
    recall: float  # share of injected rows at or above the threshold
    clean_alarm_rate: float  # share of clean rows at or above the threshold
    event_hit_rate: float  # share of injections with at least one injected row flagged


def summarize_cell(
    labels: Sequence[np.ndarray], scores: Sequence[np.ndarray], threshold: float
) -> CellSummary:
    """Summarize a detector's scores over several injections (scored rows only, aligned)."""
    if not labels or len(labels) != len(scores):
        raise ValueError("Need the same, non-zero number of label and score arrays.")
    for y, s in zip(labels, scores, strict=True):
        if y.shape != s.shape:
            raise ValueError("Each labels array must match its scores array.")
    y_all = np.concatenate(labels).astype(bool)
    s_all = np.concatenate(scores)
    if not y_all.any() or y_all.all():
        raise ValueError("Need both injected and clean rows.")
    flagged = s_all >= threshold
    hits = [
        bool((s[y.astype(bool)] >= threshold).any()) for y, s in zip(labels, scores, strict=True)
    ]
    return CellSummary(
        n_injections=len(labels),
        ap=float(average_precision_score(y_all, s_all)),
        recall=float(flagged[y_all].mean()),
        clean_alarm_rate=float(flagged[~y_all].mean()),
        event_hit_rate=float(np.mean(hits)),
    )
