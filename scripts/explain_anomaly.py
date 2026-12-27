"""Print the SHAP explanation and the deviation view for the top-scored row of two validation files.

Usage:
    uv run python scripts/explain_anomaly.py

Loads models/ (only if its manifest verifies), the SKAB training files (deviation ranges) and
validation files. For the first two validation files (sorted ids) whose top score reaches the
validation threshold, explains that top-scored row with path-dependent TreeSHAP and prints the
top features (score units and path-length units), the top sensors, and the deviation view.
Reads SKAB training and validation files; no test file. Numbers printed are unreproduced until
you rerun the script.
"""

from __future__ import annotations

import sys

import numpy as np

from telltale.anomaly.features import window_features
from telltale.config import CONFIGS_DIR, MODELS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.skab import SENSOR_COLUMNS
from telltale.explain.anomaly_inputs import load_anomaly_data
from telltale.explain.anomaly_shap import AnomalyExplainer
from telltale.explain.deviation import (
    deviation,
    fit_ranges_from_training,
    inside,
    ranked_outside,
)
from telltale.explain.rul_shap import top_features

SENSORS = list(SENSOR_COLUMNS.values())


def main() -> int:
    data = load_anomaly_data(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, SKAB_RAW_DIR)
    k, threshold = data.forest.settings.k, data.config.threshold
    explainer = AnomalyExplainer(data.forest)
    ranges = fit_ranges_from_training(data.train_files, k, SENSORS)
    print(f"threshold {threshold:.4f}; base score S(h_base) {explainer.base_score:.4f}")
    shown = 0
    for file_id in sorted(data.validation_files):
        standardized, scored, labels = data.validation_files[file_id]
        features = window_features(standardized, scored, k)
        scores = -data.forest.model.score_samples(features.to_numpy())
        top = int(np.argmax(scores))
        if scores[top] < threshold:
            continue
        row = features.iloc[[top]]
        explanation = explainer.explain(row)
        label = np.asarray(labels)[np.asarray(scored, dtype=bool)][top]
        print(f"\n{file_id}: row {row.index[0]}, score {scores[top]:.4f}, true label {int(label)}")
        print(f"  flagged (h equals base): {bool(explanation.rescale_flag[0])}")
        print("  top features (score units | path-length units, + = more anomalous):")
        sc, pl = explanation.score_units.iloc[0], explanation.path_length.iloc[0]
        for name, value in top_features(sc, 5):
            print(f"    {name:<34} {value:+8.4f} | {pl[name]:+8.3f}")
        print("  top sensors by summed |contribution|:")
        importance = explanation.sensor_importance(SENSORS).iloc[0]
        for name, value in top_features(importance, 3):
            print(f"    {name:<34} {value:8.4f}")
        dev = deviation(row[SENSORS], ranges).iloc[0]
        outside = ranked_outside(dev, 3)
        print("  deviation view (range widths outside normal):")
        if outside:
            for name, value in outside:
                print(f"    {name:<34} {value:+8.3f}")
        else:
            print("    all sensors inside their normal range")
        print(f"  inside normal range: {len(inside(dev))} of {len(dev)} sensors")
        shown += 1
        if shown == 2:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
