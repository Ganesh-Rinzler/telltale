"""Tests for the RUL feature pipeline, on small hand-made and random frames (no raw data)."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from telltale.rul.features import (
    FeatureSpec,
    build_features,
    cut_features,
    feature_names,
    fit_feature_spec,
    standardize,
    transform,
    window_features,
)

IDENTITY = FeatureSpec(("s",), {"s": 0.0}, {"s": 1.0}, {})


def engine(unit: int, **columns: list[float]) -> pd.DataFrame:
    """One engine with cycles 1..n and the given columns."""
    n = len(next(iter(columns.values())))
    return pd.DataFrame({"unit": unit, "cycle": range(1, n + 1), **columns})


def random_frame(units: list[int], n: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat(
        [engine(u, a=list(rng.normal(size=n)), b=list(rng.normal(size=n) * 5)) for u in units],
        ignore_index=True,
    )


def feats(frame: pd.DataFrame, k: int, spec: FeatureSpec = IDENTITY) -> pd.DataFrame:
    return window_features(standardize(frame, spec), spec, k)


# --- window statistics by hand ---


def test_last_mean_std_slope_by_hand() -> None:
    f = feats(engine(1, s=[1.0, 3.0, 5.0]), k=3)
    assert f.columns.tolist() == ["s__last", "s__mean", "s__std", "s__slope"]
    assert f.loc[(1, 1)].tolist() == pytest.approx([1.0, 1.0, 0.0, 0.0])
    assert f.loc[(1, 2)].tolist() == pytest.approx([3.0, 2.0, 1.0, 2.0])
    assert f.loc[(1, 3)].tolist() == pytest.approx([5.0, 3.0, math.sqrt(8 / 3), 2.0])


def test_the_window_is_the_last_k_cycles() -> None:
    # k = 2 at cycle 3 sees values 3 and 5 only: mean 4, population std 1, slope 2.
    f = feats(engine(1, s=[1.0, 3.0, 5.0]), k=2)
    assert f.loc[(1, 3)].tolist() == pytest.approx([5.0, 4.0, 1.0, 2.0])


def test_slope_is_least_squares_not_end_to_end() -> None:
    # Values 0, 0, 6 over cycles 1..3: sum((x-2)(y-2)) / sum((x-2)^2) = (2 + 0 + 4) / 2 = 3.
    assert feats(engine(1, s=[0.0, 0.0, 6.0]), k=3).loc[(1, 3), "s__slope"] == pytest.approx(3.0)
    # 0, 6, 0 starts and ends at the same value: end to end is 0 and so is the fitted slope.
    assert feats(engine(1, s=[0.0, 6.0, 0.0]), k=3).loc[(1, 3), "s__slope"] == pytest.approx(0.0)
    # 0, 6, 0, 6: x centred -1.5, -.5, .5, 1.5; y - 3 = -3, 3, -3, 3; (4.5 - 1.5 - 1.5 + 4.5) / 5.
    # End to end would be (6 - 0) / 3 = 2, so this separates the two.
    assert feats(engine(1, s=[0.0, 6.0, 0.0, 6.0]), k=4).loc[(1, 4), "s__slope"] == pytest.approx(
        1.2
    )


def test_a_constant_sensor_has_no_spread_and_no_slope() -> None:
    f = feats(engine(1, s=[2.0] * 6), k=4)
    assert f["s__std"].abs().max() < 1e-12
    assert f["s__slope"].abs().max() < 1e-12
    assert f["s__mean"].tolist() == pytest.approx([2.0] * 6)


# --- short history: the cycles that exist, undefined is 0 ---


def test_first_cycle_has_zero_std_and_zero_slope_for_any_k() -> None:
    frame = random_frame([1, 2])
    for k in (1, 3, 50):
        f = feats(
            frame,
            k,
            FeatureSpec(("a", "b"), dict.fromkeys("ab", 0.0), dict.fromkeys("ab", 1.0), {}),
        )
        first = f.xs(1, level="cycle")
        assert (first[["a__std", "b__std", "a__slope", "b__slope"]] == 0.0).all().all()
        assert first["a__mean"].tolist() == first["a__last"].tolist()


def test_k_larger_than_the_engine_uses_the_whole_engine() -> None:
    frame = engine(1, s=[1.0, 3.0, 5.0])
    pd.testing.assert_frame_equal(feats(frame, 3), feats(frame, 100))


def test_a_different_k_changes_rows_only_after_the_shorter_window_fills() -> None:
    frame = engine(1, s=[1.0, 4.0, 2.0, 8.0, 3.0, 9.0])
    short, long_ = feats(frame, 2), feats(frame, 3)
    pd.testing.assert_frame_equal(short.iloc[:2], long_.iloc[:2])  # cycles 1, 2: same cycles seen
    assert not short.iloc[2].equals(long_.iloc[2])


@pytest.mark.parametrize("k", [1, 2, 5, 30, 1000])
def test_no_nan_or_infinite_value_for_any_k(k: int) -> None:
    spec = FeatureSpec(("a", "b"), dict.fromkeys("ab", 0.0), dict.fromkeys("ab", 1.0), {})
    f = feats(random_frame([1, 2, 3]), k, spec)
    assert np.isfinite(f.to_numpy()).all()


def test_k_one_is_the_value_itself() -> None:
    f = feats(engine(1, s=[1.0, 3.0, 5.0]), k=1)
    assert f["s__last"].tolist() == f["s__mean"].tolist() == [1.0, 3.0, 5.0]
    assert (f[["s__std", "s__slope"]] == 0.0).all().all()


# --- no look-ahead ---

SPEC_AB = FeatureSpec(("a", "b"), {"a": 0.5, "b": -1.0}, {"a": 2.0, "b": 3.0}, {})


@pytest.mark.parametrize("t", [1, 4, 11])
@pytest.mark.parametrize("k", [1, 3, 7, 30])
def test_changing_cycles_after_t_never_changes_features_up_to_t(t: int, k: int) -> None:
    frame = random_frame([1, 2])
    changed = frame.copy()
    later = changed["cycle"] > t
    changed.loc[later, ["a", "b"]] = changed.loc[later, ["a", "b"]] * 100 + 7
    before, after = transform(frame, SPEC_AB, k), transform(changed, SPEC_AB, k)
    upto = before.index.get_level_values("cycle") <= t
    pd.testing.assert_frame_equal(before[upto], after[upto])  # exactly equal, not approximately
    if t < 12:
        assert not before[~upto].equals(after[~upto])  # the check does bite after t


@pytest.mark.parametrize("k", [3, 30])
def test_truncating_an_engine_gives_the_same_features_at_the_cut(k: int) -> None:
    frame = random_frame([1])
    full = transform(frame, SPEC_AB, k)
    for cut in range(1, 13):
        truncated = transform(frame[frame["cycle"] <= cut], SPEC_AB, k)
        pd.testing.assert_series_equal(truncated.loc[(1, cut)], full.loc[(1, cut)])


def test_engines_are_independent() -> None:
    one, two = random_frame([1], seed=1), random_frame([2], seed=2)
    together = transform(pd.concat([one, two], ignore_index=True), SPEC_AB, 5)
    alone = pd.concat([transform(one, SPEC_AB, 5), transform(two, SPEC_AB, 5)])
    pd.testing.assert_frame_equal(together, alone)


def test_row_order_of_the_input_does_not_matter() -> None:
    frame = random_frame([1, 2])
    shuffled = frame.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(transform(frame, SPEC_AB, 4), transform(shuffled, SPEC_AB, 4))


def test_cycles_must_be_consecutive() -> None:
    gap = engine(1, s=[1.0, 2.0, 3.0])
    gap.loc[2, "cycle"] = 4
    with pytest.raises(ValueError, match="consecutive"):
        standardize(gap, IDENTITY)


# --- fitting: nothing comes from validation engines ---


def _fit_frame() -> pd.DataFrame:
    """Units 1, 2 (fit, 100 rows each) and 3 (validation, 100 rows)."""
    n = 100
    rng = np.random.default_rng(4)
    rows = []
    for unit in (1, 2, 3):
        rows.append(
            engine(
                unit,
                const=[5.0] * n,
                share96=[1.0] * 96 + [2.0] * 4,
                share95=[1.0] * 95 + [2.0] * 5,
                share90=[1.0] * 90 + [2.0] * 10,
                # constant in fit units, varies only in the validation unit
                only_validation=([3.0] * n if unit != 3 else list(rng.normal(size=n))),
                free=list(rng.normal(size=n)),
            )
        )
    return pd.concat(rows, ignore_index=True)


COLUMNS = ["const", "share96", "share95", "share90", "only_validation", "free"]


def test_drop_rule_on_hand_frame() -> None:
    spec = fit_feature_spec(_fit_frame(), [1, 2], columns=COLUMNS)
    assert spec.columns == ("share90", "free")
    assert spec.dropped["const"] == "constant"
    assert spec.dropped["only_validation"] == "constant"  # decided on fit rows only
    assert spec.dropped["share96"].startswith("near-constant")
    assert spec.dropped["share95"].startswith("near-constant")  # exactly 95% is dropped
    assert "share90" not in spec.dropped


def test_mean_and_std_are_those_of_the_fit_rows_population_std() -> None:
    frame = pd.concat([engine(1, s=[0.0, 2.0]), engine(2, s=[4.0, 6.0]), engine(3, s=[1e6, 2e6])])
    spec = fit_feature_spec(frame, [1, 2], columns=["s"])
    assert spec.mean["s"] == 3.0
    assert spec.std["s"] == pytest.approx(math.sqrt(5.0))  # values 0, 2, 4, 6: variance 5


def test_changing_validation_engines_never_changes_the_spec() -> None:
    frame = _fit_frame()
    changed = frame.copy()
    validation = changed["unit"] == 3
    changed.loc[validation, COLUMNS] = changed.loc[validation, COLUMNS] * 1000 + 9
    assert fit_feature_spec(frame, [1, 2], columns=COLUMNS) == fit_feature_spec(
        changed, [1, 2], columns=COLUMNS
    )
    # Not trivially so: a different set of fit units does change it.
    assert fit_feature_spec(frame, [1, 2, 3], columns=COLUMNS) != fit_feature_spec(
        frame, [1, 2], columns=COLUMNS
    )


def test_applying_a_spec_does_not_change_it() -> None:
    frame = _fit_frame()
    spec = fit_feature_spec(frame, [1, 2], columns=COLUMNS)
    copy = replace(spec, mean=dict(spec.mean), std=dict(spec.std), dropped=dict(spec.dropped))
    transform(frame[frame["unit"] == 3], spec, 5)
    assert spec == copy


def test_build_features_returns_only_the_fit_engines() -> None:
    spec, features = build_features(_fit_frame().assign(rul=0), [1, 2], 4, COLUMNS)
    assert sorted(features.index.get_level_values("unit").unique()) == [1, 2]
    assert features.columns.tolist() == feature_names(spec)
    assert spec.dropped["only_validation"] == "constant"


@pytest.mark.parametrize(
    ("units", "message"),
    [([], "no units given"), ([1, 99], "99")],
)
def test_fit_units_must_exist(units: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fit_feature_spec(_fit_frame(), units, columns=COLUMNS)


def test_fit_rejects_an_all_constant_selection_and_missing_values() -> None:
    with pytest.raises(ValueError, match="No column is left"):
        fit_feature_spec(_fit_frame(), [1, 2], columns=["const", "share96"])
    broken = _fit_frame()
    broken.loc[0, "free"] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        fit_feature_spec(broken, [1, 2], columns=COLUMNS)


def test_a_kept_column_with_a_tiny_spread_is_refused() -> None:
    frame = engine(1, s=[1.0, 1.0 + 1e-12] * 10)
    with pytest.raises(ValueError, match="std below"):
        fit_feature_spec(frame, [1], columns=["s"])


# --- standardize and the rest ---


def test_standardize_by_hand_and_keeps_only_the_kept_columns() -> None:
    spec = FeatureSpec(("a",), {"a": 10.0}, {"a": 2.0}, {})
    frame = engine(1, a=[10.0, 14.0], other=[1.0, 2.0]).assign(rul=[1, 0])
    out = standardize(frame, spec)
    assert out.columns.tolist() == ["unit", "cycle", "a"]
    assert out["a"].tolist() == [0.0, 2.0]


def test_standardize_rejects_missing_columns_and_values() -> None:
    with pytest.raises(ValueError, match="lacks columns"):
        standardize(engine(1, x=[1.0]), IDENTITY)
    with pytest.raises(ValueError, match="finite"):
        standardize(engine(1, s=[1.0, np.nan]), IDENTITY)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_bad_k(k) -> None:
    with pytest.raises(ValueError, match="k must be"):
        window_features(standardize(engine(1, s=[1.0, 2.0]), IDENTITY), IDENTITY, k)


def test_feature_names_are_column_major_in_statistic_order() -> None:
    assert feature_names(SPEC_AB) == [
        "a__last", "a__mean", "a__std", "a__slope",
        "b__last", "b__mean", "b__std", "b__slope",
    ]  # fmt: skip
    assert transform(random_frame([1]), SPEC_AB, 3).columns.tolist() == feature_names(SPEC_AB)


def test_cut_features_picks_the_rows_in_order() -> None:
    f = transform(random_frame([1, 2]), SPEC_AB, 3)
    picked = cut_features(f, {2: [5, 9], 1: [4]})
    assert picked.index.tolist() == [(2, 5), (2, 9), (1, 4)]
    pd.testing.assert_series_equal(picked.loc[(2, 9)], f.loc[(2, 9)])
    with pytest.raises(ValueError, match="No features"):
        cut_features(f, {1: [99]})
