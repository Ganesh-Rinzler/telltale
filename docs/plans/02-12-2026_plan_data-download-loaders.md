# Plan: TAT-11 Data download and loaders

Parent: TAT-11 (GitHub #14), Stage 0 · Branch: `TAT-11-data-download-and-loaders` · Date: 2026-12-02

## Goal

Get both datasets onto disk reproducibly (pinned source and SHA-256 recorded) and load them into clean, validated DataFrames that every later stage uses. Nothing here opens, summarizes or computes statistics on the real data; exploration is TAT-16. The RUL cap and splits are out of scope.

## Shared decisions

- **Paths:** `telltale.config` gets `SKAB_RAW_DIR = RAW_DATA_DIR / "skab"` (TAT-12) and `CMAPSS_RAW_DIR = RAW_DATA_DIR / "cmapss"` (TAT-13). Scripts and loaders read paths only from there.
- **Testable loaders:** each public loader takes an optional `data_dir: Path | None = None` argument that defaults to the config path. Tests point it at `tests/fixtures/...`; nothing in tests touches `data/raw/`.
- **Network:** `urllib.request` with a generic `User-Agent: telltale-downloader` and a timeout. No personal details in requests.
- **Untrusted downloads:** files are only written and hashed, never executed. Zip members are written by basename into the target folder (no path from inside the archive is trusted), so a crafted path cannot escape `data/raw/cmapss/`.
- **Dependencies:** pandas and numpy (runtime) are added with `uv add` in **TAT-14**, the first sub-ticket that needs them, with a decisions.md row. matplotlib and ipykernel (dev) move to **TAT-16**, where they are first used, with their own row. TAT-12 and TAT-13 are standard library only.
- **Download-script tests:** the pure, network-free functions (SKAB count check, C-MAPSS nested-zip extraction) are split out inside each script and tested by loading the script with `importlib` from `tests/test_download_scripts.py`. Network code is not tested.

## TAT-12 (#15): SKAB download script [boilerplate]

**Files**
- `scripts/download_skab.py` (new)
- `src/telltale/config.py` (add `SKAB_RAW_DIR`)

**Approach**
1. List files at the pinned commit `b2c0d46c2971dcbfe71e26087b6d231998bb91c2` with the GitHub git-trees API (`https://api.github.com/repos/waico/SKAB/git/trees/<sha>?recursive=1`), keep blobs matching `data/<subfolder>/<name>.csv`. See open question 1.
2. Check counts before downloading anything: total 35, and per folder anomaly-free 1, valve1 16, valve2 4, other 14. Any mismatch → print expected vs found and exit non-zero.
3. Download each from `https://raw.githubusercontent.com/waico/SKAB/<sha>/data/<subfolder>/<name>.csv` to `data/raw/skab/<subfolder>/<name>.csv`. Skip existing files unless `--force`. Write to a `.part` file and rename on success, so an interrupted run never leaves a half file that later counts as "existing".
4. Write `data/raw/skab/SOURCE.txt`: repo URL, commit SHA, download date (UTC, ISO), then one line per file `sha256  relative/path` (hashes computed from disk, so skipped files are included).
5. No code taken from the SKAB repo; only its data URLs.

**Tests:** `tests/test_download_scripts.py` (new): `check_counts` passes on the expected 1/16/4/14 layout and raises when a file is missing or extra (synthetic path lists, no network). The download itself is verified by running the script at the end, with your OK.

## TAT-13 (#16): C-MAPSS download script [boilerplate]

**Files**
- `scripts/download_cmapss.py` (new)
- `src/telltale/config.py` (add `CMAPSS_RAW_DIR`)

**Approach**
1. Download `https://data.nasa.gov/docs/legacy/CMAPSSData.zip` to `data/raw/cmapss/CMAPSSData.zip` (`.part` then rename; skip if present unless `--force`). On any network/HTTP error: print the error, the landing page `https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data`, and where to place the zip manually so a rerun picks it up, then exit non-zero.
2. Open the archive and walk it recursively: any member ending in `.zip` is opened in memory and walked the same way (handles the known nested-zip packaging), and any member whose basename is one of the 12 expected files (`train_FD00k.txt`, `test_FD00k.txt`, `RUL_FD00k.txt`, k = 1..4) is written flat into `data/raw/cmapss/`. Folder structure inside the archive is ignored. Other members (readme, PDF) are not extracted. Before extracting, print the archive's member list (names only) so the layout is visible.
3. If any of the 12 files is missing after the walk, list which and exit non-zero.
4. Write `data/raw/cmapss/SOURCE.txt`: URL, download date, SHA-256 of the zip, SHA-256 of the three FD001 files.

**Tests:** add to `tests/test_download_scripts.py`: build a synthetic outer zip in memory containing a folder and an inner zip that holds the 12 expected files (dummy text) plus a member with a `../` path; assert all 12 land flat in `tmp_path`, nothing is written outside it, and a missing file raises.

## TAT-14 (#17): SKAB loader [core, learning loop]

**Files**
- `pyproject.toml`, `uv.lock` (via `uv add pandas numpy`)
- `docs/decisions.md` (row: 2026-12-02, "Stage 0 dependencies: pandas, numpy", alternatives: none, reason: data loading)
- `src/telltale/data/__init__.py`, `src/telltale/data/skab.py` (new)
- `tests/fixtures/README.md` (states that all fixtures are synthetic)
- `tests/fixtures/skab/anomaly-free/anomaly-free.csv`, `tests/fixtures/skab/valve1/{0,2,10}.csv`, `tests/fixtures/skab/valve2/2.csv` (tiny synthetic, 3–5 rows each, invented values; `valve1/2` and `valve1/10` test the numeric sort)
- `tests/fixtures/skab_bad/valve1/0.csv` (missing `Pressure`), `1.csv` (anomaly-free header outside the anomaly-free file), `2.csv` (label value 2)
- `tests/test_skab_loader.py` (new)

**Approach**
- `list_skab_files(data_dir=None) -> list[str]`: every `<subfolder>/<stem>` under the folder. Sorted by folder name, then numerically by stem where the stem is a number, so `valve1/2` comes before `valve1/10` (plain string sort would not). Raises `FileNotFoundError` with a "run scripts/download_skab.py" hint if the folder is missing.
- `load_skab_file(file_id, data_dir=None) -> pd.DataFrame`: `pd.read_csv(sep=";")`; check the header against the expected raw names (`datetime`, `Accelerometer1RMS`, `Accelerometer2RMS`, `Current`, `Pressure`, `Temperature`, `Thermocouple`, `Voltage`, `Volume Flow RateRMS`, `anomaly`, `changepoint`), raise `ValueError` listing missing and unexpected columns; rename to snake_case (`accelerometer1_rms`, `accelerometer2_rms`, `current`, `pressure`, `temperature`, `thermocouple`, `voltage`, `volume_flow_rate_rms`); parse `datetime` as the index; sensors `float64`; `anomaly` and `changepoint` `int64`. Unknown `file_id` raises a clear error.
- The raw names above come from the public SKAB documentation, not from opening the files. If the real header differs, the loader fails loudly when first run and I'll come back to you.

**Tests** (synthetic fixtures only)
- list order and ids, including the numeric sort case; missing folder error
- columns, names and order; dtypes; datetime index parsed and named
- label values preserved row by row
- bad header → `ValueError` naming the missing column; unknown id → error
- anomaly-free file: the 9-column header is accepted for `anomaly-free/anomaly-free` only, and `anomaly = 0`, `changepoint = 0` are added; the same 9-column header in any other file raises

**Learning loop:** concept brief before writing; you predict before `pytest` runs; walkthrough; one change-and-predict; 2–3 explain-back questions for `docs/decisions.md`.

## TAT-15 (#18): C-MAPSS loader with RUL labels [core, learning loop]

**Files**
- `src/telltale/data/cmapss.py` (new)
- `tests/fixtures/cmapss/train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (synthetic: 2–3 units, a few cycles each, trailing spaces as in the real format)
- `tests/test_cmapss_loader.py` (new)

**Approach**
- `load_cmapss(subset="FD001", split="train", data_dir=None) -> pd.DataFrame`. `subset` must be one of FD001–FD004 and `split` one of train/test, else `ValueError`.
- Read with `sep=r"\s+"`, `header=None` (whitespace regex absorbs the trailing spaces); require exactly 26 columns, else `ValueError`; name them `unit, cycle, setting_1..3, sensor_1..21`; `unit`, `cycle` as int, the rest float.
- Train: `rul = groupby(unit).cycle.transform("max") - cycle`.
- Test: read `RUL_FDxxx.txt` (one value per line, line i = i-th unit in ascending unit order); require line count == number of units, else `ValueError`; `rul = true_last_rul[unit] + (last_cycle[unit] - cycle)`.
- `rul` is int; no capping. Rows sorted by unit, cycle.

**Tests** (synthetic fixtures only)
- columns, order and dtypes for both splits
- train RUL hand-computed: last cycle of each unit has rul 0, first has max_cycle − 1
- test RUL hand-computed: last row of each unit equals its RUL-file value; earlier rows count up by one per cycle
- RUL-file length mismatch, wrong column count, bad subset/split → `ValueError`

**Added during implementation (2026-12-03)**
- Extra loader checks: missing values (a row cut short), non-integer `unit`/`cycle`, duplicate unit and cycle, negative or non-integer RUL values, missing file (`FileNotFoundError` pointing to the download script).
- Extra tests: values land in the right columns; RUL lines follow ascending unit order even if the file is unsorted; no cap on a 200-cycle engine; short row, duplicate cycle and missing file rejected. Error cases write their invented files to `tmp_path`.
- `tests/fixtures/README.md` lists the `cmapss/` fixtures.

**Learning loop:** as for TAT-14.

## End of ticket

With your confirmation: run both download scripts, then `uv run ruff check .` and `uv run pytest`. I report the script output (counts, files written) but do not open or describe the data contents.

## Commits (you make them)

- Plan: `TAT-11: Plan: add data download and loaders plan`
- Then one or more per sub-ticket, e.g. `TAT-12: SKAB download: add pinned download script with hashes`

## Resolved questions (2026-12-02)

1. **Listing SKAB files:** GitHub trees API at the pinned SHA. Approved.
2. **anomaly-free file:** the loader adds `anomaly = 0` and `changepoint = 0` for that file only, so every file has the same schema. Approved.
3. **Download-script tests:** small tests of the pure functions (count check, nested-zip extraction) via `importlib`. Approved.
4. **matplotlib and ipykernel:** moved to TAT-16. Approved.

## Open questions

None.
