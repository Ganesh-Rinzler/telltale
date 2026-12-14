"""Synthetic anomaly recovery: Isolation Forest and both z-scores, by type and magnitude.

Usage:
    uv run python scripts/run_synthetic.py

Injects spike, level shift, drift and noise bursts (set magnitudes, in sigma = the fixed z-score's
fitted normal std) into normal rows of the VALIDATION files, each cut at its first real anomaly;
files with fewer than 150 scored rows left are skipped and named. Scores with the three frozen
detectors (configs/iforest.json, zscore.json, zscore_fixed.json) at their stored thresholds and
reports, per type and magnitude: AP (injected vs clean rows), recall, alarm rate on clean rows,
and the event-level hit rate. Synthetic results are separate from the real ones: own MLflow
experiment skab-iforest-synthetic, never pooled with real data. Before anything else it refits the
forest and checks that it reproduces the stored threshold on the real validation files; if not, it
stops. Only training and validation files are loaded; there is no code path for the test split.
Every number printed is unreproduced until you rerun this script yourself.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import sklearn

from telltale.anomaly.fixed_zscore import FixedZscore, fixed_zscore_scores
from telltale.anomaly.iforest import (
    SEED,
    IForestSettings,
    evaluate_iforest,
    fit_iforest,
    iforest_scores,
)
from telltale.anomaly.iforest_config import read_iforest_config
from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import fit_std_floor, protocol_window
from telltale.anomaly.synthetic import (
    KINDS,
    MAGNITUDES,
    MIN_SCORED_ROWS,
    REPEATS,
    cut_at_first_anomaly,
    draw_onset,
    inject,
    injection_rng,
    sigma_from_fixed,
    summarize_cell,
)
from telltale.anomaly.zscore import rolling_zscore_scores
from telltale.anomaly.zscore_config import FixedZscoreConfig, read_config, read_zscore_config
from telltale.config import CONFIGS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.splits import SKAB, load_manifest, manifest_filename, split_ids
from telltale.eval.tracking import tracked_run

EXPERIMENT = "skab-iforest-synthetic"


@dataclass(frozen=True)
class Detector:
    name: str
    score: Callable[[pd.DataFrame, np.ndarray], np.ndarray]
    threshold: float


def main() -> int:
    manifest = load_manifest(SPLITS_DIR / manifest_filename(SKAB), None)
    window_rows = protocol_window(manifest)

    train_frames = load_frames(split_ids(manifest, "train"), SKAB_RAW_DIR)
    std_floor = fit_std_floor((sensors_only(f) for f in train_frames.values()), window_rows)
    train = prepare_files(train_frames, window_rows, std_floor)
    validation = prepare_files(
        load_frames(split_ids(manifest, "validation"), SKAB_RAW_DIR), window_rows, std_floor
    )

    # Frozen detectors from their configs.
    forest_config = read_iforest_config(CONFIGS_DIR / "iforest.json")
    if forest_config.sklearn_version != sklearn.__version__:
        print(
            f"WARNING: config built with scikit-learn {forest_config.sklearn_version}, "
            f"running {sklearn.__version__}."
        )
    settings = IForestSettings(
        forest_config.k, forest_config.n_estimators, forest_config.max_samples
    )
    fitted = fit_iforest(train, settings, forest_config.random_state)
    refit = evaluate_iforest(fitted, validation)
    if not math.isclose(refit.threshold, forest_config.threshold, rel_tol=1e-9):
        print(
            f"STOP: the refit threshold {refit.threshold} differs from the config's "
            f"{forest_config.threshold}; the stored threshold does not apply."
        )
        return 1
    rolling_config = read_zscore_config(CONFIGS_DIR / "zscore.json")
    fixed_config = read_config(CONFIGS_DIR / "zscore_fixed.json", FixedZscoreConfig)
    fixed_model = FixedZscore(
        mean=pd.Series(fixed_config.mean), std=pd.Series(fixed_config.std),
        floor=fixed_config.zscore_floor, n_files=0, n_rows=0,
    )  # fmt: skip
    sigma = sigma_from_fixed(fixed_model.std, fixed_config.zscore_floor)
    rolling_window = rolling_config.window
    detectors = [
        Detector(
            "isolation forest",
            lambda f, s: iforest_scores(fitted, f, s),
            forest_config.threshold,
        ),
        Detector(
            f"rolling z w={rolling_window}",
            lambda f, s: rolling_zscore_scores(f, s, rolling_window),
            rolling_config.threshold,
        ),
        Detector(
            "fixed z-score",
            lambda f, s: fixed_zscore_scores(fixed_model, f, s),
            fixed_config.threshold,
        ),
    ]
    print("The forest refit reproduces the stored threshold; thresholds are the real-data ones.\n")

    kept = {}
    for file_id, prepared in validation.items():
        cut = cut_at_first_anomaly(prepared)
        if cut is None:
            print(
                f"skipped {file_id}: under {MIN_SCORED_ROWS} scored rows before its first anomaly"
            )
        else:
            kept[file_id] = cut
    if not kept:
        print("No validation file is long enough; nothing to inject into.")
        return 1
    print(
        f"used {len(kept)} files: "
        + ", ".join(f"{fid} ({int(sc.sum())} scored rows)" for fid, (_, sc, _) in kept.items())
        + "\n"
    )

    sensors = list(sigma.index)
    metrics: dict[str, float] = {}
    print("SYNTHETIC results (injected into clean validation rows; not comparable with real F1).")
    print(f"{REPEATS} injections per file per cell; sigma = fixed z-score normal std.")
    for kind_index, kind in enumerate(KINDS):
        print(f"\n{kind}")
        print(
            f"  {'mag':>4} {'detector':<18}{'AP':>7}{'recall':>8}"
            f"{'clean alarm':>13}{'event hit':>11}"
        )
        for mag_index, magnitude in enumerate(MAGNITUDES[kind]):
            per_detector: dict[str, tuple[list, list]] = {d.name: ([], []) for d in detectors}
            for file_index, (_file_id, (frame, scored, _)) in enumerate(kept.items()):
                for repeat in range(REPEATS):
                    rng = injection_rng(SEED, kind_index, mag_index, file_index, repeat)
                    sensor = sensors[int(rng.integers(len(sensors)))]
                    onset = draw_onset(len(frame), window_rows, kind, rng)
                    injected, mask = inject(
                        frame,
                        window_rows,
                        kind,
                        magnitude,
                        sensor,
                        onset,
                        float(sigma[sensor]),
                        rng,
                    )
                    for detector in detectors:
                        labels, scores = per_detector[detector.name]
                        labels.append(mask[scored].astype(int))
                        scores.append(detector.score(injected, scored))
            for detector in detectors:
                labels, scores = per_detector[detector.name]
                cell = summarize_cell(labels, scores, detector.threshold)
                print(
                    f"  {magnitude:>4g} {detector.name:<18}{cell.ap:>7.3f}{cell.recall:>8.3f}"
                    f"{cell.clean_alarm_rate:>13.3f}{cell.event_hit_rate:>11.3f}"
                )
                key = f"{detector.name.split()[0]}.{kind}.{magnitude:g}"
                metrics |= {f"ap.{key}": cell.ap, f"recall.{key}": cell.recall,
                            f"clean_alarm.{key}": cell.clean_alarm_rate,
                            f"event_hit.{key}": cell.event_hit_rate}  # fmt: skip
    params = {
        "synthetic": "true", "eval_version": 2, "seed": SEED, "repeats": REPEATS,
        "n_files": len(kept), "files": ",".join(kept), "window_rows": window_rows,
        "sigma": "fixed z-score fitted normal std", "iforest_k": settings.k,
    }  # fmt: skip
    config_files = [
        CONFIGS_DIR / name for name in ("iforest.json", "zscore.json", "zscore_fixed.json")
    ]
    with tracked_run(EXPERIMENT, "validation", params, config_files=config_files) as run:
        run.log_metrics(metrics)
    print("\nAll numbers above are UNREPRODUCED until you rerun this script yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
