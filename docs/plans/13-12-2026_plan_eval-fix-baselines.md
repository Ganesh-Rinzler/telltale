# Plan: Evaluation fix: trivial baseline and average precision (TAT-39)

Parent: TAT-39 (GitHub #51, Stage 1), branch `TAT-39-eval-fix-baselines`. No sub-tickets: every commit uses `TAT-39`. After each natural piece of work I stop, list the files, suggest a commit message and wait for "next".

## Why

On validation, the rolling z-score's F1-optimal threshold flags almost every row, and its pooled plain F1 equals the F1 of flagging every row (both unreproduced). Without that reference, a detector can "beat" the baseline without detecting anything. This ticket adds the reference and a threshold-free ranking metric. Nothing about threshold selection changes.

## Decisions already made (Ganesh)

- Pooled plain F1 stays the headline and the threshold-selection objective. The choice rule and `configs/zscore.json` do not change.
- **A:** a "flag every row" reference baseline, reported in every results table next to each detector.
- **B:** average precision (AP) as a threshold-free secondary metric: pooled over all scored rows of all files (scores and labels concatenated), plus a per-file AP table as a diagnostic. Implemented with `sklearn.metrics.average_precision_score`; `scikit-learn` is added now (it is in the PRD stack, and Isolation Forest needs it anyway).
- **New exit criterion for Stage 1:** "Isolation Forest beats both the rolling z-score and the flag-every-row reference on pooled plain F1 on the held-out test files; average precision is reported for all three."

## Scope and integrity

- Training and validation files only; no test file is loaded. Test files stay for TAT-37.
- No number goes in any doc. The `decisions.md` rows state facts, not metrics. Every number the script prints is unreproduced until Ganesh reruns `select_zscore.py`.
- Dependency: `uv add scikit-learn` (changes `pyproject.toml` and `uv.lock`). In the PRD stack, and you asked for it.

## 1. Metrics (core, learning loop)

**Files:** `src/telltale/eval/metrics.py` (extended), `tests/test_metrics.py` (extended), `pyproject.toml`, `uv.lock`.

**Flag-every-row reference**
- `flag_all(labels_by_file: Mapping[str, ArrayLike]) -> Report`: the same `Report` as `score_files`, built from labels alone by predicting every row as an alarm (it calls `score_files` with an all-True prediction, so the edge-case rules are reused). Pooled: TP = anomalous rows, FP = normal rows, FN = 0, so precision equals the anomaly share, recall is 1 and F1 = 2p / (1 + p). Point adjustment changes nothing, because every row is already flagged, so only the plain report is needed.
- Per file, the same numbers for that file (diagnostic).

**Average precision**
- `average_precision(y_true, scores) -> float`: validates inputs the way the other metrics do (labels via `as_labels`; scores one-dimensional, finite, same length, non-empty), raises if there are no anomalous rows, then calls `average_precision_score`. Tied scores form one step, so a constant score gives AP equal to the anomaly share.
- `score_ranking(files: Mapping[str, tuple[ArrayLike, ArrayLike]]) -> RankingReport`: `pooled` (all scored rows of all files concatenated) and `per_file` (`None` for a file with no anomalous rows, as in `Report`).
- Caveat written in the docstring: pooling ranks rows from different files against each other, so it assumes scores are comparable across files. Protocol C standardization is what makes that reasonable here; per-file AP does not need the assumption.
- AP is computed on plain scores only; there is no point-adjusted AP.

**Tests (hand-made arrays)**
- Flag-all: 10 rows with 4 anomalous give counts (4, 6, 0, 0), precision 0.4, recall 1.0, F1 = 4/7; two files pooled vs per file; a file with no anomalies gives `None` per file but its rows still add false alarms to the pool; empty pool of positives raises.
- AP: perfect ranking = 1; reversed ranking = (1/7 + 2/8 + 3/9 + 4/10) / 4 on the 10-row example; constant score = anomaly share; an interleaved case worked out in a comment (labels 1, 0, 1, 0 in score order give (1/1 + 2/3) / 2); a brute-force reimplementation of the AP formula agrees with sklearn on random data with no ties.
- Pooled AP: two files whose pooled AP differs from the mean of per-file APs; per-file `None` when a file has no anomalies.
- Errors: no anomalous rows in the pool, NaN or infinite scores, length mismatch, empty input, labels other than 0/1.

**Learning loop (steps 1–3 now; 4–5 deferred to the end of Stage 1)**
Concept brief first. Before running the new tests I ask for predictions of AP on a small hand-made example for three score vectors: a perfect ranking, a reversed ranking, and a constant score. Walkthrough after. Step 4 and 5 items are added to the deferred list.

## 2. Selection script and MLflow reporting

**Files:** `src/telltale/anomaly/zscore_select.py`, `scripts/select_zscore.py`, `tests/test_zscore_select.py`.

- `WindowResult` gains `ap: RankingReport` (pooled and per-file AP of the window's scores, independent of the threshold) and `flag_all: Report` (labels of the same scored rows). `evaluate_window` fills both; `choose_window` and `select_threshold` are untouched.
- MLflow, one run per `w` as before. New metrics: `pooled_ap`, `ap.<file>`, `flag_all_precision`, `flag_all_recall`, `flag_all_f1`, and `flag_all_f1.<file>`. Existing metrics and params keep their names.
- Printed table, per window: rows for plain, point-adjusted and **flag-all** (P/R/F1), pooled AP, the alarm rate of the chosen threshold (alarms divided by scored rows), and the per-file table gains AP and flag-all F1 columns (diagnostic only). If the chosen threshold's pooled counts equal the flag-all counts exactly, the script prints that plainly ("the chosen threshold flags every scored row: it is the flag-every-row reference").
- Every printed block ends with the existing "UNREPRODUCED" line.
- Config: `configs/zscore.json` and the choice rule are not changed. See open question 2 for how a rerun behaves when the config exists.

**Tests:** `evaluate_window` returns a flag-all report whose pooled precision equals the anomaly share of the scored rows; unscored labels never enter the flag-all counts or AP; AP is the same for any threshold; `WindowResult` helper in the tests updated.

## 3. Docs

**Files:** `docs/decisions.md`, `docs/PRD.md`.

- `decisions.md` rows (2026-12-13, facts only, no numbers):
  1. Flag-every-row reference baseline reported next to every detector. Alternative: none (the detector's F1 alone). Reason: without it a detector can beat a baseline without detecting.
  2. Average precision as a threshold-free secondary metric (pooled, with a per-file diagnostic). Alternative: AUROC. Reason: AP depends on the anomaly share, like F1, so it compares against the same reference.
  3. Stage 1 exit criterion changed to the wording above. Reason: beating a degenerate baseline proves nothing.
  4. Finding: on validation the rolling z-score's F1-optimal threshold collapses to flag-every-row. Consequence: the baseline is a floor, not a working detector; `configs/zscore.json` stays as the frozen baseline setting.
  5. Dependency: scikit-learn (PRD stack; average precision now, Isolation Forest next).
- `docs/PRD.md`, Stage 1: the **Exit** line (line 128) replaced with the new criterion; in **Evaluation** (line 127) one added sentence: the flag-every-row reference appears in every results table, and average precision is reported as a secondary metric. The PRD has no exit-criterion table, only these bullet lines; the Goals line ("beat a rolling z-score baseline") is left as it is, since it stays true.

## Final check

`uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest -rs`, output shown.

## Decisions (Ganesh, 2026-12-13)

Plan approved. Open questions:
1. Print "equals flag-every-row" only when the counts are exactly equal; always print the alarm rate and the F1 gap to flag-all.
2. Without `--force` the script runs everything, writes nothing to `configs/`, and prints whether the chosen settings match `configs/zscore.json`. `--force` stays the only way to rewrite it.
3. Experiment name stays `skab-zscore`. The new runs are marked `eval_version=2` so they can be told apart from the 8 earlier runs. `tracked_run` has fixed tags, so this is logged as a param (filterable in the MLflow UI) instead of changing the tracking helper; say if you want a real tag.

## Open questions (resolved, kept for the record)

1. **Wording of the "flags every row" message.** The current selection flags about 99.7% of rows, not 100%, so an exact-equality check would not fire. Proposal: print the exact-equality message only when the counts are identical, and always print the alarm rate and the gap between the chosen pooled plain F1 and the flag-all F1 so the near-collapse is visible without a made-up cutoff. OK?
2. **Rerunning the script when `configs/zscore.json` exists.** Today it refuses unless `--force`. To let you reproduce the new table without rewriting the config, proposal: without `--force`, the script runs everything, does not write the config, and prints whether the chosen settings match the existing file (window and threshold identical). `--force` still overwrites; a missing config is still written. The matching check is a small tested function in `zscore_config.py`. OK, or do you prefer a new flag such as `--no-write` and keep the refusal?
3. **MLflow duplicates.** Each rerun adds 4 runs per script run (8 validation runs exist already). Fine to leave as is (the helper's tags show the commit), or should the new runs go to a new experiment name (e.g. `skab-zscore-v2`) so they are separate from the earlier ones? I'd leave the name.
