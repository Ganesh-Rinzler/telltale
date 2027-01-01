"""Points, contributions and reference values for the faithfulness evaluation (TAT-77).

Reads the model folder only after its manifest verifies; FD001 training files (fit and validation
engines) and SKAB training and validation files. No test file, of either dataset, is loaded here.
The anomaly points are selected from scores and the threshold before the explainer is built.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from telltale.anomaly.features import window_features
from telltale.anomaly.iforest import training_rows
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab import SENSOR_COLUMNS
from telltale.explain.anomaly_inputs import load_anomaly_data
from telltale.explain.anomaly_shap import AnomalyExplainer, sensor_of
from telltale.explain.deviation import DeviationRanges, fit_ranges_from_training
from telltale.explain.faithfulness import Predict, select_alarm_points
from telltale.explain.rul_shap import RulExplainer
from telltale.rul import final_eval as fe
from telltale.rul.baselines import select_engines
from telltale.rul.features import transform
from telltale.rul.gbm_config import read_gbm_config
from telltale.serving import manifest as manifest_module
from telltale.serving import rul as rul_serving

SENSORS = list(SENSOR_COLUMNS.values())
SENSOR_SEPARATOR = "__"


@dataclass(frozen=True)
class FaithfulnessInput:
    """Everything evaluate() needs for one model."""

    predict: Predict
    x: pd.DataFrame  # the points, model input columns
    contributions: np.ndarray  # same shape as x
    reference: np.ndarray  # training median of each column
    groups: np.ndarray  # engine or file of each point
    sensor_of_column: Callable[[str], str]


@dataclass(frozen=True)
class AnomalyFaithfulnessInput(FaithfulnessInput):
    selection: dict[str, np.ndarray] | None = None  # file -> positions of the alarms explained
    labels: np.ndarray | None = None  # true label of each point
    ranges: DeviationRanges | None = None
    n_alarms: dict[str, int] | None = None  # alarms per file before the cap


def load_rul_input(
    models_dir: Path, configs_dir: Path, splits_dir: Path, cmapss_dir: Path
) -> FaithfulnessInput:
    problems = manifest_module.verify_manifest(models_dir, configs_dir, splits_dir)
    if problems:
        raise RuntimeError("The model folder does not match its manifest:\n" + "\n".join(problems))
    bundle = rul_serving.load_bundle(models_dir)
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
    x = transform(validation_frame, bundle.spec, gbm.k).loc[points.keys()]
    fit_features = transform(frame[frame["unit"].isin(fit_units)], bundle.spec, gbm.k)
    reference = fit_features.median().to_numpy()
    contributions = RulExplainer(bundle.point).explain(x).contributions.to_numpy()
    columns = list(x.columns)

    def predict(values: np.ndarray) -> np.ndarray:
        return bundle.point.predict(pd.DataFrame(values, columns=columns))

    return FaithfulnessInput(
        predict=predict,
        x=x,
        contributions=contributions,
        reference=reference,
        groups=np.asarray(x.index.get_level_values("unit")),
        sensor_of_column=lambda name: name.rsplit(SENSOR_SEPARATOR, 1)[0],
    )


def load_anomaly_input(
    models_dir: Path,
    configs_dir: Path,
    splits_dir: Path,
    skab_dir: Path,
    on_selected: Callable[[dict[str, np.ndarray], dict[str, int]], None] | None = None,
) -> AnomalyFaithfulnessInput:
    """Select the alarms, call on_selected with them, and only then build the explainer."""
    data = load_anomaly_data(models_dir, configs_dir, splits_dir, skab_dir)
    k, threshold = data.forest.settings.k, data.config.threshold
    features: dict[str, pd.DataFrame] = {}
    scores: dict[str, np.ndarray] = {}
    truth: dict[str, np.ndarray] = {}
    for file_id in sorted(data.validation_files):
        standardized, scored, labels = data.validation_files[file_id]
        features[file_id] = window_features(standardized, scored, k)
        scores[file_id] = -data.forest.model.score_samples(features[file_id].to_numpy())
        truth[file_id] = np.asarray(labels)[np.asarray(scored, dtype=bool)]
    selection = select_alarm_points(scores, threshold)
    n_alarms = {f: int((scores[f] >= threshold).sum()) for f in scores}
    if on_selected is not None:
        on_selected(selection, n_alarms)

    explainer = AnomalyExplainer(data.forest)
    files = [f for f in sorted(selection) if len(selection[f])]
    x = pd.concat([features[f].iloc[selection[f]] for f in files])
    groups = np.concatenate([[f] * len(selection[f]) for f in files])
    labels_all = np.concatenate([truth[f][selection[f]] for f in files])
    contributions = explainer.explain(x).score_units.to_numpy()
    reference = training_rows(data.train_files, k)[0].median().to_numpy()
    model = data.forest.model
    return AnomalyFaithfulnessInput(
        predict=lambda values: -model.score_samples(values),
        x=x,
        contributions=contributions,
        reference=reference,
        groups=groups,
        sensor_of_column=lambda name: sensor_of(name, SENSORS),
        selection=selection,
        labels=labels_all,
        ranges=fit_ranges_from_training(data.train_files, k, SENSORS),
        n_alarms=n_alarms,
    )
