"""Evidence for the validation points, built through the same services the API uses.

Reads the model folder only after its manifest verifies, the FD001 training file (fit and
validation engines; its validation cuts are frozen in data/splits) and the SKAB validation files.
No test file of either dataset is loaded here, and nothing is fitted: the services score and
explain exactly as the explain endpoints do, from raw histories and raw recordings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from telltale.anomaly.iforest_config import read_iforest_config
from telltale.anomaly.prepare import load_frames, sensors_only
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import FEATURE_COLUMNS, load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.explain.deviation import read_ranges
from telltale.explain.faithfulness import select_alarm_points
from telltale.narrative.evidence import TOP_N, anomaly_evidence, rul_evidence
from telltale.narrative.points import Point, development_and_evaluation
from telltale.rul.baselines import select_engines
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config
from telltale.serving import anomaly as anomaly_serving
from telltale.serving import manifest as manifest_module
from telltale.serving import rul as rul_serving
from telltale.serving.explain import AnomalyExplainService, RulExplainService


class ValidationSource:
    """The validation histories and recordings, and the services that make evidence from them."""

    def __init__(
        self,
        models_dir: Path,
        configs_dir: Path,
        splits_dir: Path,
        cmapss_dir: Path,
        skab_dir: Path,
    ):
        problems = manifest_module.verify_manifest(models_dir, configs_dir, splits_dir)
        if problems:
            raise RuntimeError(
                "The model folder does not match its manifest:\n" + "\n".join(problems)
            )
        rul = rul_serving.RulService(
            rul_serving.load_bundle(models_dir),
            read_gbm_config(configs_dir / "rul_gbm.json"),
            read_intervals_config(configs_dir / "rul_intervals.json"),
        )
        anomaly = anomaly_serving.AnomalyService(
            anomaly_serving.load_forest(models_dir),
            read_iforest_config(configs_dir / "iforest.json"),
        )
        self.rul = rul
        self.anomaly = anomaly
        self._rul_explain = RulExplainService(rul)
        self._anomaly_explain = AnomalyExplainService(
            anomaly, read_ranges(models_dir / anomaly_serving.RANGES_FILE)
        )

        fd001 = splits.load_manifest(splits_dir / splits.manifest_filename(splits.FD001), None)
        fd001_sha = splits.manifest_sha256(splits_dir / splits.manifest_filename(splits.FD001))
        train = load_cmapss("FD001", "train", cmapss_dir)
        lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
        cuts_doc = cuts_module.load_cuts(
            splits_dir / cuts_module.CUTS_FILENAME, fd001, lifetimes, fd001_sha
        )
        self.validation_units = [int(u) for u in splits.split_ids(fd001, "validation")]
        fit_units = splits.split_ids(fd001, "fit")
        frame = select_engines(train, fit_units, self.validation_units)
        self._engines = {
            int(u): g[["cycle", *FEATURE_COLUMNS]].reset_index(drop=True)
            for u, g in frame[frame["unit"].isin(self.validation_units)].groupby("unit")
        }
        self.cuts = cuts_module.cut_points(cuts_doc)

        skab = splits.load_manifest(splits_dir / splits.manifest_filename(splits.SKAB), None)
        raw = load_frames(splits.split_ids(skab, "validation"), skab_dir)
        self._recordings = {file_id: sensors_only(f) for file_id, f in raw.items()}
        scores = {f: self.anomaly.score(r).scores for f, r in self._recordings.items()}
        self.rows_not_scored = self.anomaly.window_rows
        self.n_alarms = {f: int((s >= self.anomaly.threshold).sum()) for f, s in scores.items()}
        # Every alarm position (within the scored rows) of each validation file, for round 2.
        self.alarm_positions = {
            f: np.flatnonzero(np.asarray(s) >= self.anomaly.threshold).tolist()
            for f, s in scores.items()
        }
        self.lifetimes = lifetimes
        self.selection: dict[str, np.ndarray] = select_alarm_points(scores, self.anomaly.threshold)

    def points(self) -> tuple[list[Point], list[Point]]:
        """(development points, evaluation points), by the rule in telltale.narrative.points."""
        return development_and_evaluation(self.validation_units, self.cuts, self.selection)

    def evidence(self, points: list[Point]) -> dict[Point, dict]:
        """The evidence of each point. Anomaly points of one file are explained in one call."""
        out: dict[Point, dict] = {}
        by_file: dict[str, list[Point]] = {}
        for point in points:
            if point.kind == "rul":
                out[point] = self._rul_evidence(int(point.group), point.position)
            elif point.kind == "anomaly":
                by_file.setdefault(point.group, []).append(point)
            else:
                raise ValueError(f"Unknown kind {point.kind!r}.")
        for file_id, group in by_file.items():
            out.update(self._anomaly_evidence(file_id, group))
        return {p: out[p] for p in points}

    def _rul_evidence(self, unit: int, cycle: int) -> dict:
        engine = self._engines[unit]
        history = engine[engine["cycle"] <= cycle].reset_index(drop=True)
        if len(history) != cycle:
            raise ValueError(f"Engine {unit} has no cycle {cycle}.")
        return rul_evidence(self.rul.predict(history), self._rul_explain.explain(history, TOP_N))

    def _anomaly_evidence(self, file_id: str, points: list[Point]) -> dict[Point, dict]:
        recording = self._recordings[file_id]
        indexes = [self.rows_not_scored + p.position for p in points]
        result = self._anomaly_explain.explain(recording, indexes, TOP_N)
        out = {}
        for point, row in zip(points, result.rows, strict=True):
            if not row.alarm:
                raise ValueError(f"{point.point_id} was selected as an alarm but is not one.")
            out[point] = anomaly_evidence(
                row, result.threshold, len(anomaly_serving.SENSORS), result.base_score
            )
        return out
