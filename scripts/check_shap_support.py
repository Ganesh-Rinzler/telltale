"""Check that shap's TreeExplainer accepts the served models and that its values add up.

Usage:
    uv run python scripts/check_shap_support.py

Loads models/ (only if its manifest verifies), the 100 FD001 validation cuts and 200 seeded SKAB
validation rows, runs tree_path_dependent TreeSHAP on each model and prints the largest gap
between the summed contributions and the model output. Exit code 1 if either model is not
additive within the tolerance. Reads FD001 training files and SKAB validation files; no test
file. Numbers printed are unreproduced until you rerun the script yourself.
"""

from __future__ import annotations

import sys

import shap
import sklearn

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, MODELS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.explain.check_inputs import load_check_inputs
from telltale.explain.support import TOLERANCE, check_forest, check_rul


def main() -> int:
    inputs = load_check_inputs(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    print(f"shap {shap.__version__}, scikit-learn {sklearn.__version__}, tolerance {TOLERANCE}")
    results = [
        check_rul(inputs.rul_model, inputs.rul_x),
        check_forest(inputs.forest.model, inputs.anomaly_x),
    ]
    for r in results:
        print(f"\n{r.model} / tree_path_dependent")
        if r.error:
            print(f"  REFUSED: {r.error}")
            continue
        print(f"  rows {r.n_rows}, expected value {r.expected_value:.6f}")
        for name, diff in r.max_abs_diff.items():
            mark = "  <- equal" if diff <= TOLERANCE else ""
            print(f"  max |raw sum - {name}| = {diff:.3e}{mark}")
    ok = all(r.passed for r in results)
    print("\nadditivity:", "PASS" if ok else "FAIL (stop and report)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
