"""post hoc: read after the one-time test run; nothing is tuned from it.

Usage:
    uv run python scripts/posthoc_failure_analysis.py

Describes where the frozen Isolation Forest (configs/iforest.json, refit from the training files)
misses anomalies and raises false alarms on the 7 SKAB test files, for
docs/stage1-failure-analysis.md (TAT-41). Print-only: no MLflow, no files written, no threshold or
setting chosen. It refuses to run until reports/stage1_test_results.md exists, so it cannot be used
before the one-time run. Every number printed is unreproduced until you rerun this script yourself.
"""

from __future__ import annotations

import sys

import numpy as np

from telltale.anomaly.final_eval import score_detectors
from telltale.anomaly.iforest import IForestSettings, fit_iforest, iforest_scores
from telltale.anomaly.iforest_config import read_iforest_config
from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import fit_std_floor, protocol_window
from telltale.config import CONFIGS_DIR, PROJECT_ROOT, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.splits import SKAB, load_manifest, manifest_filename, split_ids
from telltale.eval.metrics import segments

REPORT_PATH = PROJECT_ROOT / "reports" / "stage1_test_results.md"
NEAR = 100  # rows; the window length k of the chosen forest


def main() -> int:
    if not REPORT_PATH.exists():
        print(f"REFUSED: {REPORT_PATH.name} does not exist; run the one-time test run first.")
        return 1
    manifest = load_manifest(SPLITS_DIR / manifest_filename(SKAB), None)
    window_rows = protocol_window(manifest)
    train_frames = load_frames(split_ids(manifest, "train"), SKAB_RAW_DIR)
    floor = fit_std_floor((sensors_only(f) for f in train_frames.values()), window_rows)
    config = read_iforest_config(CONFIGS_DIR / "iforest.json")
    settings = IForestSettings(config.k, config.n_estimators, config.max_samples)
    forest = fit_iforest(
        prepare_files(train_frames, window_rows, floor), settings, seed=config.random_state
    )
    files = prepare_files(
        load_frames(split_ids(manifest, "test"), SKAB_RAW_DIR), window_rows, floor
    )
    scores, labels = score_detectors(files, {"forest": lambda s, m: iforest_scores(forest, s, m)})

    print("POST HOC description of the saved test run. UNREPRODUCED until you rerun it.")
    print(f"threshold {config.threshold:.6f}; alarm = score >= threshold\n")
    near = {"before": [0, 0], "after": [0, 0]}  # [within NEAR rows of the segment, farther]
    for file_id, (standardized, scored, _) in files.items():
        truth = labels[file_id].astype(bool)
        score = scores["forest"][file_id]
        alarm = score >= config.threshold
        found = segments(truth)
        print(f"== {file_id}: scored {len(truth)}, anomalous {truth.sum()}, segments {found}")
        tp, fp, fn = (alarm & truth).sum(), (alarm & ~truth).sum(), (~alarm & truth).sum()
        print(f"   alarms {alarm.sum()}  TP {tp}  FP {fp}  FN {fn}  recall {tp / truth.sum():.2f}")
        print(
            f"   median score: normal {np.median(score[~truth]):.3f}, "
            f"anomalous {np.median(score[truth]):.3f}"
        )
        values = standardized.to_numpy()[scored]
        spread = np.maximum(values[~truth].std(axis=0, ddof=1), 1e-9)
        shift = (values[truth].mean(axis=0) - values[~truth].mean(axis=0)) / spread
        top = np.argsort(-np.abs(shift))[:3]
        print(
            "   largest shifts, anomalous minus normal rows, in normal-row std: "
            + ", ".join(f"{standardized.columns[i]} {shift[i]:+.1f}" for i in top)
        )
        false_alarms = np.flatnonzero(alarm & ~truth)
        for start, end in found:  # end is exclusive
            before, after = false_alarms[false_alarms < start], false_alarms[false_alarms >= end]
            close_before = int((before >= start - NEAR).sum())
            close_after = int((after < end + NEAR).sum())
            near["before"][0] += close_before
            near["before"][1] += len(before) - close_before
            near["after"][0] += close_after
            near["after"][1] += len(after) - close_after
            print(
                f"   false alarms before the segment {len(before)} (within {NEAR} rows of onset "
                f"{close_before}); after it {len(after)} (within {NEAR} rows of its end "
                f"{close_after})"
            )
        print()
    for side, (close, far) in near.items():
        print(f"false alarms {side} the segment: {close} within {NEAR} rows, {far} farther")
    print(
        "Post hoc: nothing is tuned from these numbers. UNREPRODUCED until you rerun this script."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
