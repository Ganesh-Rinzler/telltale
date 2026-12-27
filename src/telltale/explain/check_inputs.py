"""The real models and validation rows for the shap support check (TAT-74).

Reads the model folder only after its manifest verifies, FD001 training files (fit and validation
engines) and SKAB validation files. No test file, of either dataset, is loaded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from telltale.anomaly.features import window_features
from telltale.anomaly.iforest import SEED, FittedForest
from telltale.anomaly.iforest_config import read_iforest_config
from telltale.anomaly.prepare import load_frames, prepare_files
from telltale.anomaly.preprocess import protocol_window
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.rul import final_eval as fe
from telltale.rul.baselines import select_engines
from telltale.rul.features import transform
from telltale.rul.gbm_config import read_gbm_config
from telltale.serving import anomaly as anomaly_serving
from telltale.serving import manifest as manifest_module
from telltale.serving import rul as rul_serving

ANOMALY_CHECK_ROWS = 200


@dataclass(frozen=True)
class CheckInputs:
    rul_model: object
    rul_x: pd.DataFrame  # the 100 validation cuts
    rul_true: np.ndarray  # true RUL at those cuts, same order
    forest: FittedForest
    anomaly_x: pd.DataFrame  # 200 validation rows, seeded (for this check only)


def load_check_inputs(
    models_dir: Path, configs_dir: Path, splits_dir: Path, cmapss_dir: Path, skab_dir: Path
) -> CheckInputs:
    problems = manifest_module.verify_manifest(models_dir, configs_dir, splits_dir)
    if problems:
        raise RuntimeError("The model folder does not match its manifest:\n" + "\n".join(problems))
    bundle = rul_serving.load_bundle(models_dir)
    forest = anomaly_serving.load_forest(models_dir)

    # RUL: the validation cut features.
    gbm = read_gbm_config(configs_dir / "rul_gbm.json")
    manifest = splits.load_manifest(splits_dir / splits.manifest_filename(splits.FD001), None)
    manifest_sha = splits.manifest_sha256(splits_dir / splits.manifest_filename(splits.FD001))
    train = load_cmapss("FD001", "train", cmapss_dir)
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
    cuts_doc = cuts_module.load_cuts(
        splits_dir / cuts_module.CUTS_FILENAME, manifest, lifetimes, manifest_sha
    )
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    frame = select_engines(train, fit_units, validation_units)
    points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)
    validation_frame = frame[frame["unit"].isin(validation_units)]
    rul_x = transform(validation_frame, bundle.spec, gbm.k).loc[points.keys()]

    # Anomaly: validation rows (a seeded sample, for this check only).
    skab_manifest = splits.load_manifest(splits_dir / splits.manifest_filename(splits.SKAB), None)
    config = read_iforest_config(configs_dir / "iforest.json")
    floor = pd.Series(config.std_floor)
    window_rows = protocol_window(skab_manifest)
    validation_files = prepare_files(
        load_frames(splits.split_ids(skab_manifest, "validation"), skab_dir), window_rows, floor
    )
    pooled = pd.concat(
        [
            window_features(std, scored, forest.settings.k)
            for std, scored, _ in validation_files.values()
        ]
    )
    pick = np.sort(
        np.random.default_rng(SEED).choice(len(pooled), size=ANOMALY_CHECK_ROWS, replace=False)
    )
    return CheckInputs(bundle.point, rul_x, points.true_rul, forest, pooled.iloc[pick])
