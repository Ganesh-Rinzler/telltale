# Plan: TAT-16 Data exploration

Parent: TAT-16 (GitHub #19), Stage 0 · Branch: `TAT-16-data-exploration` · Date: 2026-12-03

## Goal

Answer specific questions about SKAB and C-MAPSS FD001 that feed the coming decisions (SKAB protocol, FD001 validation and calibration engines, in TAT-21/TAT-22). Descriptive only: no detectors, no thresholds, no scoring, no choice between options.

## Shared decisions

- **Data access:** only through `telltale.data.skab` and `telltale.data.cmapss`.
- **Logic vs notebooks:** anything with a rule that could be wrong is a small function in `src/telltale/data/` with synthetic-fixture tests. Notebooks only call it, make tables and plots, and stay short (a markdown line with the question, then one or two cells).
- **Tests never depend on notebooks or on `data/raw/`.**
- **Running notebooks:** after your prediction, I run the code cells once with a temporary script in the session scratchpad (stdlib JSON + `exec`, plots saved there as PNG), so no extra dependency is needed and the committed `.ipynb` never holds outputs. You reproduce by running the notebook in VS Code, then **Clear All Outputs** before committing.
- **No IPython magics** in cells, so the temporary runner can execute them.
- **Numbers:** everything I report is unreproduced until you have run the notebooks.

## TAT-17 (#20): SKAB exploration

**Files**
- `pyproject.toml`, `uv.lock` (`uv add --dev matplotlib ipykernel`)
- `docs/decisions.md` (row: 2026-12-03, "Stage 0 dev dependencies: matplotlib, ipykernel")
- `src/telltale/data/skab_profile.py` (new)
- `tests/test_skab_profile.py` (new)
- `notebooks/00_skab_eda.ipynb` (new)

**Functions** (each takes one loaded DataFrame, or a dict of file id to DataFrame)
- `time_index_summary(df)`: rows, duration, median / min / max interval, number of intervals that differ from the median, duplicated timestamps, backward steps, missing sensor values.
- `anomaly_segments(anomaly)`: list of contiguous runs of 1 as (start position, end position exclusive). Gives anomaly share, segment count, segment lengths and the normal prefix length (rows and seconds before the first start).
- `sensor_shift(df)`: per sensor, mean and std on normal and anomalous rows, and `(mean_anom - mean_normal) / std_normal`; NaN where that std is 0 or a class is empty.
- `normal_levels(files)`: per file and sensor, mean and std of normal rows.
- `changepoint_alignment(df)`: for each changepoint row, its offset in rows to the nearest anomaly transition (first anomalous row, or first normal row after a segment); also transitions that have no changepoint.

**Notebook, by question**
1. Table per file of `time_index_summary`, plus a per-group aggregate. Missing labels: the loader casts labels to int and fails on a missing value, so a successful load of every file shows there are none. The anomaly-free file's labels are added by the loader, not measured, and are shown as such.
2. Anomaly share, segment count and segment lengths per file; files with a count other than 1 are listed.
3. Normal prefix length per file (rows and seconds).
4. Per file `sensor_shift`, summarised per group as the median and range across files, with the number of files shifting up and down. Per file first, because pooling files with different baselines would mix file differences with anomaly shifts. Plots: one file per group (the first id in each, fixed in advance), 8 sensors, anomaly region shaded.
5. `normal_levels`: per sensor, spread of file means compared with the typical within-file std; one strip plot per sensor. The anomaly-free file is included for reference.
6. `changepoint_alignment` summarised per group; one zoomed plot showing both columns.

**Tests:** hand-built frames: irregular interval, duplicated and backward timestamp, NaN sensor; segments at the start, middle and end, none, all ones; shift values hand-computed, zero std and empty class; changepoint on a transition, off by some rows, and no anomaly at all.

## TAT-18 (#21): C-MAPSS exploration and findings

**Files**
- `src/telltale/data/cmapss.py` (add `count_units`)
- `src/telltale/data/cmapss_profile.py` (new)
- `tests/test_cmapss_loader.py` (extend), `tests/test_cmapss_profile.py` (new)
- `notebooks/01_cmapss_eda.ipynb` (new)
- `docs/stage0-findings.md` (new)

**Test-set handling:** `load_cmapss(split="test")` reads the test sensor values and `RUL_FD001.txt`, so the notebook never calls it. `count_units(subset, split)` reads only the first (unit) column of the cycle file and never opens the RUL file. A test checks it works with no RUL file present.

**Functions**
- `engine_lifetimes(df)`: max cycle per unit.
- `column_variability(df)`: per setting and sensor, distinct values, std, min, max, share of the most common value.
- `trend_by_engine(df)`: per engine and sensor, rank correlation with `rul` (pandas rank then Pearson, no SciPy); summarised as median absolute value and sign agreement across engines. Constant series give NaN.
- `correlated_groups(corr, min_abs_r)`: connected groups of columns linked by `|r| >= min_abs_r`. A display grouping only; shown at 0.8 and 0.9.

**Notebook, by question** (FD001 training data; test: unit count only)
1. Engines, rows, lifetime summary and histogram.
2. `column_variability` table; constant columns and few-valued columns listed with their counts.
3. `trend_by_engine` ranking; plots of sensors against `rul` (axis reversed, so failure is on the right) for the shortest, median and longest engine plus 3 drawn with a fixed seed.
4. Correlation heatmap of non-constant columns, pooled over rows and as the median of per-engine correlations, with the groups.

**Findings doc:** one short section per question (SKAB 1–6, FD001 1–4) with key numbers, marked unreproduced, then **Implications**: options with pros and cons for
- the SKAB protocol (A: split by file, learn normal from normal rows of training files; B: fit on each file's normal prefix);
- the number of FD001 validation and calibration engines.

No option is chosen. Written and committed under TAT-18.

**Tests:** hand-built frames for each function; constant column; a sensor that rises, falls and is flat as `rul` falls; two correlated blocks plus a lone column.

## Learning loop

`skab_profile.py`, `cmapss_profile.py` and `count_units` are new code: concept brief before writing, your prediction before `pytest` runs, then walkthrough and one change-and-predict. Before each notebook runs you predict (SKAB: rows per file, anomaly share; FD001: lifetimes, total rows), and I show prediction against result afterwards. Explain-back questions join the list deferred to the end of Stage 0. Dependency install, decisions row and plot cells are boilerplate.

## Commits (you make them)

- Plan: `TAT-16: Plan: add data exploration plan`
- `TAT-17: SKAB EDA: add profile functions and exploration notebook`
- `TAT-18: C-MAPSS EDA: add FD001 exploration and stage 0 findings`

Clear All Outputs in both notebooks before committing.

## Open questions

1. **SKAB exploration sees future test files.** No SKAB split exists yet, and the questions are per file, so you will see sensor values and labels of files that later land in test. Consequence: choices informed by these plots (which sensors, window length, protocol) are partly informed by test data, and the final SKAB numbers cannot be called fully blind. Proposed: explore all files as asked, use the findings only for split and protocol design, make later feature and threshold choices from training and validation files only, and record this limitation in the findings doc. Alternative: freeze the SKAB file split first (from file names only) and explore only non-test files.
2. **`count_units` instead of the test loader** (see TAT-18). OK?
