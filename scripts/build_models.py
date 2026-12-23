"""Refit the frozen models, check they are the validated ones, and save them for the API.

Usage:
    uv run python scripts/build_models.py [--models-dir DIR]

Refits the FD001 point and quantile models and the SKAB Isolation Forest exactly as the configs
say, proves each reproduces what was selected (validation RMSE, conformal quantiles, logged
interval metrics, std floor, threshold), and only then writes the joblib files and manifest.json
to the model folder (default: models/, gitignored). Reads FD001 training files and SKAB training
and validation files; no test file. Logs one provenance run per model family to MLflow.
Numbers printed are unreproduced until you rerun the script yourself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from telltale.config import MODELS_DIR
from telltale.serving.build import Refused, build_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args(argv)
    try:
        manifest = build_all(models_dir=args.models_dir)
    except Refused as refusal:
        print(f"REFUSED. Nothing was written. Problems:\n{refusal}")
        return 1
    for family, recorded in manifest["families"].items():
        print(f"{family}: model version {recorded['version']}")
    print(f"Wrote {args.models_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
