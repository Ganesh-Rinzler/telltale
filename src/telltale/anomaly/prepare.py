"""Load SKAB files and prepare them for scoring under protocol C.

The caller decides which file ids come in (and so which split); nothing here knows split names.
A prepared file is (standardized sensors, scored mask, labels of ALL rows). The labels are kept
whole so the caller can mask them with the same scored mask.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from telltale.anomaly.preprocess import standardize_file
from telltale.data.skab import LABEL_COLUMNS, load_skab_file

# One file: protocol-C-standardized sensors, the scored mask, and the labels of ALL rows.
PreparedFile = tuple[pd.DataFrame, np.ndarray, np.ndarray]


def load_frames(file_ids: Iterable[str], raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load whole SKAB files (sensors and labels) for the given ids."""
    return {file_id: load_skab_file(file_id, raw_dir) for file_id in file_ids}


def sensors_only(frame: pd.DataFrame) -> pd.DataFrame:
    """The sensor columns of a loaded file, without the label columns."""
    return frame.drop(columns=list(LABEL_COLUMNS))


def prepare_files(
    frames: Mapping[str, pd.DataFrame], window_rows: int, std_floor: pd.Series
) -> dict[str, PreparedFile]:
    """Standardize each file with its own first window_rows rows (protocol C)."""
    prepared: dict[str, PreparedFile] = {}
    for file_id, frame in frames.items():
        standardized, scored = standardize_file(sensors_only(frame), window_rows, std_floor)
        prepared[file_id] = (standardized, scored, frame["anomaly"].to_numpy())
    return prepared
