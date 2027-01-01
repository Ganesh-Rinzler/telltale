"""The real forest, training files and validation files for the anomaly explanations (TAT-76).

Reads the model folder only after its manifest verifies, SKAB training files (the deviation
ranges) and SKAB validation files (the rows to explain). No test file is loaded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from telltale.anomaly.iforest import FittedForest
from telltale.anomaly.iforest_config import IForestConfig, read_iforest_config
from telltale.anomaly.prepare import PreparedFile, load_frames, prepare_files
from telltale.anomaly.preprocess import protocol_window
from telltale.data import splits
from telltale.serving import anomaly as anomaly_serving
from telltale.serving import manifest as manifest_module


@dataclass(frozen=True)
class AnomalyData:
    forest: FittedForest
    config: IForestConfig
    train_files: dict[str, PreparedFile]
    validation_files: dict[str, PreparedFile]


def load_anomaly_data(
    models_dir: Path, configs_dir: Path, splits_dir: Path, skab_dir: Path
) -> AnomalyData:
    problems = manifest_module.verify_manifest(models_dir, configs_dir, splits_dir)
    if problems:
        raise RuntimeError("The model folder does not match its manifest:\n" + "\n".join(problems))
    forest = anomaly_serving.load_forest(models_dir)
    manifest = splits.load_manifest(splits_dir / splits.manifest_filename(splits.SKAB), None)
    config = read_iforest_config(configs_dir / "iforest.json")
    floor = pd.Series(config.std_floor)
    window_rows = protocol_window(manifest)
    train = prepare_files(
        load_frames(splits.split_ids(manifest, "train"), skab_dir), window_rows, floor
    )
    validation = prepare_files(
        load_frames(splits.split_ids(manifest, "validation"), skab_dir), window_rows, floor
    )
    return AnomalyData(forest, config, train, validation)
