"""Print the SHAP explanation of three FD001 validation cuts: early, middle, near failure.

Usage:
    uv run python scripts/explain_rul.py

Loads models/ (only if its manifest verifies) and the 100 frozen validation cuts, explains the
point model with path-dependent TreeSHAP and prints, per cut, the prediction, the base value,
the top features and the top sensors. Reads FD001 training files and SKAB validation files (the
shared loader); no test file. Numbers printed are unreproduced until you rerun the script.
"""

from __future__ import annotations

import sys

import numpy as np

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, MODELS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.explain.check_inputs import load_check_inputs
from telltale.explain.rul_shap import RulExplainer, top_features


def main() -> int:
    inputs = load_check_inputs(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    explanation = RulExplainer(inputs.rul_model).explain(inputs.rul_x)
    by_sensor = explanation.by_sensor()
    order = np.argsort(-inputs.rul_true, kind="stable")  # highest true RUL first
    picks = {"early": order[0], "middle": order[len(order) // 2], "near failure": order[-1]}
    print(f"base value {explanation.base_value:.2f} cycles (capped-target scale)")
    for label, i in picks.items():
        unit, cycle = inputs.rul_x.index[i]
        print(f"\n{label}: engine {unit}, cycle {cycle}, true RUL {inputs.rul_true[i]:.0f}")
        print(f"  prediction {explanation.prediction[i]:.2f}")
        print("  top features:")
        for name, value in top_features(explanation.contributions.iloc[i], 5):
            print(f"    {name:<22} {value:+8.2f}")
        print("  top sensors:")
        for name, value in top_features(by_sensor.iloc[i], 3):
            print(f"    {name:<22} {value:+8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
