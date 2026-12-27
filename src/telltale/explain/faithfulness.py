"""Faithfulness of SHAP rankings: does replacing the top-ranked features move the output more?

The rule is fixed in docs/plans/24-12-2026_plan_explanations.md (TAT-77) and in decisions.md
before any run; the constants below are that rule and are not tuned.

For a point x, model output f, a set S of units (model input columns, or all columns of a sensor
for the secondary analysis) and a reference r (the training median of each column):
    delta(S) = f(x) - f(x with the columns of S replaced by r)
T = the k top units by importance (sum of absolute contributions of the unit's columns; ties by
unit order), D_1..D_R = R random sets of k units drawn uniformly without replacement from all
units, with one numpy generator seeded SEED (points in order, draws in order).
  ratio      median over points of |delta(T)| / mean_j |delta(D_j)|
               (denominator 0 and numerator > 0: +infinity; both 0: point left out and counted)
  win share  fraction of points where |delta(T)| > median_j |delta(D_j)|     (strict)
  direction  fraction of points where sign(delta(T)) equals the sign of the summed signed
               contributions of T; delta(T) = 0 or a zero sum counts as not agreeing
H4.1 (RUL) passes if ratio >= RATIO_MIN and win share >= WIN_MIN; the Stage 4 exit (faithfulness
half) also needs direction >= DIRECTION_MIN. The same numbers are used for the anomaly model.
Reported only: the bottom-k units as a control, k = 1 and 5, a bootstrap over engines or files.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

K = 3
DRAWS = 100
SEED = 2026
RATIO_MIN = 3.0
WIN_MIN = 0.75
DIRECTION_MIN = 0.75
BOOTSTRAP_RESAMPLES = 2000
DESCRIPTIVE_K = (1, 5)

Predict = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Units:
    """Units of replacement: a name and the column positions each one covers."""

    names: list[str]
    columns: list[np.ndarray]


def column_units(names: Sequence[str]) -> Units:
    """One unit per model input column."""
    return Units(list(names), [np.array([i]) for i in range(len(names))])


def group_units(names: Sequence[str], key: Callable[[str], str]) -> Units:
    """One unit per key (for example per sensor), in order of first appearance."""
    order: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        order.setdefault(key(name), []).append(i)
    return Units(list(order), [np.array(v) for v in order.values()])


@dataclass(frozen=True)
class Faithfulness:
    """Result for one k on one set of units."""

    k: int
    n_points: int
    mean_top_effect: float  # mean |delta(T)|, descriptive
    mean_random_effect: float  # mean over points of mean_j |delta(D_j)|, descriptive
    ratio: float  # median over points; nan if no point is usable
    win_share: float
    direction: float
    n_ratio_excluded: int  # both effects zero
    n_ratio_infinite: int
    n_direction_zero: int  # delta(T) = 0 or zero summed contribution
    control_ratio: float  # the same ratio for the bottom-k units
    control_win_share: float
    per_point: dict[str, np.ndarray] = field(repr=False, default_factory=dict)


def _unit_mask(units: Units, n_columns: int) -> np.ndarray:
    mask = np.zeros((len(units.names), n_columns), dtype=bool)
    for u, cols in enumerate(units.columns):
        mask[u, cols] = True
    return mask


def _deltas(
    predict: Predict,
    x: np.ndarray,
    base: np.ndarray,
    reference: np.ndarray,
    unit_mask: np.ndarray,
    sets: np.ndarray,
) -> np.ndarray:
    """delta for each point (n) and each of m unit sets (n, m, k): f(x) - f(x replaced)."""
    n, m, _ = sets.shape
    replaced = unit_mask[sets].any(axis=2)  # (n, m, p)
    rows = np.where(replaced, reference, x[:, None, :]).reshape(n * m, -1)
    return base[:, None] - np.asarray(predict(rows), dtype=float).reshape(n, m)


def _point_ratio(top: np.ndarray, random_mean: np.ndarray) -> np.ndarray:
    """|delta(T)| / mean |delta(D)|; inf if only the denominator is 0; nan if both are."""
    ratio = np.full(len(top), np.nan)
    positive = random_mean > 0
    ratio[positive] = top[positive] / random_mean[positive]
    ratio[~positive & (top > 0)] = np.inf
    return ratio


def _median(values: np.ndarray) -> float:
    usable = values[~np.isnan(values)]
    return float(np.median(usable)) if len(usable) else math.nan


def evaluate(
    predict: Predict,
    x: np.ndarray,
    contributions: np.ndarray,
    reference: np.ndarray,
    units: Units,
    k: int = K,
    draws: int = DRAWS,
    seed: int = SEED,
) -> Faithfulness:
    """Faithfulness of the contributions' ranking at the points x (n points, p columns)."""
    x = np.asarray(x, dtype=float)
    contributions = np.asarray(contributions, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if x.shape != contributions.shape or reference.shape != (x.shape[1],):
        raise ValueError("x, contributions and reference must have matching shapes.")
    n_units = len(units.names)
    if not 1 <= k <= n_units:
        raise ValueError(f"k must be between 1 and the {n_units} units.")
    mask = _unit_mask(units, x.shape[1])
    importance = np.abs(contributions) @ mask.T.astype(float)  # (n, units)
    signed = contributions @ mask.T.astype(float)
    top = np.argsort(-importance, axis=1, kind="stable")[:, :k]
    bottom = np.argsort(importance, axis=1, kind="stable")[:, :k]

    base = np.asarray(predict(x), dtype=float)
    d_top = _deltas(predict, x, base, reference, mask, top[:, None, :])[:, 0]
    d_bottom = _deltas(predict, x, base, reference, mask, bottom[:, None, :])[:, 0]
    rng = np.random.default_rng(seed)
    sets = np.empty((len(x), draws, k), dtype=int)
    for i in range(len(x)):
        for j in range(draws):
            sets[i, j] = rng.choice(n_units, size=k, replace=False)
    d_rand = _deltas(predict, x, base, reference, mask, sets)

    abs_top, abs_bottom, abs_rand = np.abs(d_top), np.abs(d_bottom), np.abs(d_rand)
    random_mean, random_median = abs_rand.mean(axis=1), np.median(abs_rand, axis=1)
    ratio = _point_ratio(abs_top, random_mean)
    win = (abs_top > random_median).astype(float)
    signed_top = np.take_along_axis(signed, top, axis=1).sum(axis=1)
    agree = (d_top != 0) & (signed_top != 0) & (np.sign(d_top) == np.sign(signed_top))
    control = _point_ratio(abs_bottom, random_mean)
    return Faithfulness(
        k=k,
        n_points=len(x),
        mean_top_effect=float(abs_top.mean()),
        mean_random_effect=float(random_mean.mean()),
        ratio=_median(ratio),
        win_share=float(win.mean()),
        direction=float(agree.mean()),
        n_ratio_excluded=int(np.isnan(ratio).sum()),
        n_ratio_infinite=int(np.isinf(ratio).sum()),
        n_direction_zero=int(((d_top == 0) | (signed_top == 0)).sum()),
        control_ratio=_median(control),
        control_win_share=float((abs_bottom > random_median).mean()),
        per_point={
            "ratio": ratio,
            "win": win,
            "direction": agree.astype(float),
            "delta_top": d_top,
        },
    )


def bootstrap(
    result: Faithfulness,
    groups: Sequence,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> dict[str, tuple[float, float]]:
    """95% percentile intervals of ratio, win share and direction, resampling engines or files."""
    groups = np.asarray(groups)
    if len(groups) != result.n_points:
        raise ValueError("One group label per point is needed.")
    members = {g: np.flatnonzero(groups == g) for g in dict.fromkeys(groups.tolist())}
    labels = list(members)
    rng = np.random.default_rng(seed)
    ratios, wins, directions = [], [], []
    for _ in range(resamples):
        chosen = rng.integers(0, len(labels), size=len(labels))
        idx = np.concatenate([members[labels[c]] for c in chosen])
        ratios.append(_median(result.per_point["ratio"][idx]))
        wins.append(result.per_point["win"][idx].mean())
        directions.append(result.per_point["direction"][idx].mean())

    def interval(values: list[float]) -> tuple[float, float]:
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if not len(arr):
            return (math.nan, math.nan)
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "ratio": interval(ratios),
        "win_share": interval(wins),
        "direction": interval(directions),
    }


@dataclass(frozen=True)
class Verdict:
    h41: bool  # ratio and win share (the hypothesis)
    exit_faithfulness: bool  # h41 and direction


def verdict(ratio: float, win_share: float, direction: float) -> Verdict:
    """Apply the pass rule to unrounded numbers; a nan fails."""
    h41 = bool(ratio >= RATIO_MIN and win_share >= WIN_MIN)
    return Verdict(h41, bool(h41 and direction >= DIRECTION_MIN))


def select_alarm_points(
    scores: Mapping[str, np.ndarray],
    threshold: float,
    per_file: int = 25,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Positions (within each file's scored rows) of the alarms to explain.

    Uses scores and the threshold only, so it is decided before any SHAP value exists. Files in
    sorted order; one generator; a file with more than per_file alarms contributes per_file of
    them drawn without replacement, a file with fewer contributes all.
    """
    rng = np.random.default_rng(seed)
    chosen: dict[str, np.ndarray] = {}
    for file_id in sorted(scores):
        alarms = np.flatnonzero(np.asarray(scores[file_id], dtype=float) >= threshold)
        if len(alarms) > per_file:
            alarms = np.sort(alarms[rng.choice(len(alarms), size=per_file, replace=False)])
        chosen[file_id] = alarms
    return chosen
