# Plan: TAT-19 Frozen split manifests

Parent: TAT-19 (GitHub #22), Stage 0 · Branch: `TAT-19-frozen-split-manifests` · Date: 2026-12-08

## Goal

Freeze which SKAB files and which FD001 engines belong to each split, in hashed JSON manifests that every later stage reads. Claude writes the code and docs; Ganesh runs the split script with their own seed and commits the manifests. Claude never writes to `data/splits/`.

## Decisions taken (Ganesh, 2026-12-08)

- **SKAB, protocol C.** Split by file. Each file is standardized with statistics from its own first 100 rows (no labels used); those rows are never scored, for any method. One detector is trained across training files on standardized data.
  - Stratified by folder, train / validation / test: `valve1` 10/3/3, `valve2` 2/1/1, `other` 8/3/3; `anomaly-free` always in train. Totals 21 / 7 / 7.
  - Assignment uses folder and file id only, never sensor values or labels.
- **FD001.** The 100 training engines: 60 fit / 20 validation / 20 calibration, stratified by lifetime: sort by cycles to failure, form 20 consecutive bands of 5, assign 3 / 1 / 1 inside each band with the seed. The official test set (100 engines) is untouched and is the final test.
- **Stage 3 coverage target:** 90%.

## Sub-tickets

| Ticket | Issue | Work |
| --- | --- | --- |
| TAT-20 | #23 | Manifest format, builders, validator, script, tests |
| TAT-21 | #24 | SKAB manifest (Ganesh) and the documentation changes |
| TAT-22 | #25 | FD001 manifest (Ganesh) |

## TAT-20: manifest format, validator and tests

**Files**
- `src/telltale/data/splits.py` (new)
- `scripts/make_splits.py` (new)
- `tests/test_splits.py` (new): builders, validator, script, on synthetic data
- `tests/test_split_manifests.py` (new): the real manifests
- `.gitattributes` (new): `data/splits/*.json text eol=lf`

**Manifest format** (`data/splits/skab.json`)

```json
{
  "dataset": "skab",
  "version": 1,
  "seed": 0,
  "created": "YYYY-MM-DD",
  "protocol": {
    "standardization_window_rows": 100,
    "unscored_prefix_rows": 100
  },
  "splits": {
    "train": ["anomaly-free/anomaly-free", "valve1/0"],
    "validation": [],
    "test": []
  }
}
```

`cmapss_fd001.json` has the same top level, with `protocol` = `{"band_size": 5, "ratios": {"fit": 3, "validation": 1, "calibration": 1}}` and `splits` = `fit`, `validation`, `calibration`, each a list of integer unit numbers.

It also has `final_test`, which records the official test set by reference, without listing its engines:

```json
"final_test": {
  "test_FD001.txt": "<sha256>",
  "RUL_FD001.txt": "<sha256>"
}
```

The hashes are copied from `data/raw/cmapss/SOURCE.txt`, so the manifest pins which test data the final results refer to.

**Functions in `splits.py`**
- `seeded_order(ids, seed)`: orders ids by SHA-256 of `"<seed>:<id>"`. Used instead of a library random generator, so the same seed gives the same order on any Python or NumPy version.
- `build_skab_manifest(file_ids, seed, created)`: group by folder, apply `seeded_order` inside each, cut at the fixed counts. Fails if a folder or its file count differs from what the counts expect. Takes ids only, so it cannot see sensor values or labels.
- `read_source_hashes(source_path, names)`: the SHA-256 recorded in `SOURCE.txt` for each named file; fails if one is missing or malformed.
- `build_fd001_manifest(lifetimes, seed, created, final_test)`: sort by (lifetime, unit), cut into bands of 5, assign 3 / 1 / 1 by `seeded_order` inside each band. Equal lifetimes are ordered by unit number.
- `validate_manifest(manifest, expected_ids=None)`: schema and types, expected split names and protocol values, no id twice or in two splits, expected counts (per folder for SKAB, with `anomaly-free` in train; 60/20/20 for FD001). With `expected_ids`: every listed id present exactly once and no unknown id.
- `load_manifest(path, expected_ids)`: read, validate, return.
- `split_ids(manifest, split)`: the ids of one split.
- `manifest_sha256(path)`: SHA-256 of the file bytes.

Ids in each list are written in a stable order (SKAB: loader order; FD001: ascending), with LF line endings.

**Script:** `uv run python scripts/make_splits.py --dataset skab|cmapss_fd001 --seed N`
- SKAB reads only the file listing. FD001 reads `train_FD001.txt` and `SOURCE.txt`; it does not open the test or RUL file.
- Refuses to overwrite (exclusive-create mode).
- Prints counts per split, then per folder (SKAB) or per band (FD001), mean / min / max lifetime per split (FD001), and the SHA-256.
- Does not write `manifest_hashes.json`.

**Hashing:** `core.autocrlf` is `true` on this machine, so a re-checkout could turn LF into CRLF and change the hash. `.gitattributes` keeps the manifests LF everywhere, so a plain `Get-FileHash` or `sha256sum` reproduces the value.

`manifest_hashes.json` format: `{"skab.json": "<hex>", "cmapss_fd001.json": "<hex>"}`.

**Tests, synthetic**
- Same seed, same manifest; different seeds differ; input order does not matter.
- SKAB per-folder counts; `anomaly-free` always in train; wrong folder counts fail.
- FD001: every band gives 3 / 1 / 1; totals 60 / 20 / 20; ties in lifetime handled.
- Validator rejects: overlap, duplicate inside a split, missing id, unknown id, wrong type, missing key, wrong protocol value.
- Script: writes to a temporary folder, refuses to overwrite, printed hash matches the file.

**Tests, real manifests** (each skipped while its manifest is absent): schema valid, no overlap, SHA-256 equals the entry in `manifest_hashes.json` (a manifest with no entry fails). The check against the data listing runs only when `data/raw/` is present, as does a check that the test and RUL files still have the hashes in `final_test` (their bytes are hashed, never parsed).

**Learning loop:** concept brief before writing; Ganesh's prediction before `pytest` runs; walkthrough; one change with a predicted effect; explain-back questions in `docs/decisions.md`. Tests and `.gitattributes` are boilerplate.

Claude does not run the script on the real data in TAT-20, so no real assignment exists before Ganesh's predictions.

## TAT-21: SKAB manifest and documentation

1. Claude asks Ganesh to predict the per-split counts.
2. Ganesh runs the script with their seed, checks the summary, writes `manifest_hashes.json`.
3. Claude runs the validator and the real-manifest tests, and rebuilds the manifest in memory from its recorded seed to confirm it matches. No edits.

**Documentation (committed under TAT-21)**
- `docs/decisions.md`: rows for protocol C (alternatives A and B, and why); the 100-row window (conservative lower bound below the shortest prefix of 104 rows; informed by exploring all files, noted as a limitation); FD001 60/20/20 lifetime-stratified (other options from the findings); coverage target 90%.
- `docs/PRD.md`: section 4 (SKAB protocol C, FD001 split, the exception to "fit on training data only"); section 5 stage 1 and stage 3 methods; coverage "to be confirmed" removed there and from section 8; "Last updated" date.
- `CLAUDE.md`, under evaluation integrity:
  - The three roles. Training files: fitting (scalers, models). Validation files: selection (thresholds, hyperparameters, RUL cap). Test files: final scoring only. This replaces the line "Fit scalers, thresholds and any statistic on training data only".
  - Verbatim: "Exception (SKAB, protocol C): each file is standardized with statistics from its own first 100 rows; those rows are never scored. No other statistic may come from a validation or test file."
  - "Choosing thresholds on validation files, as the PRD states, is selection and stays allowed."
- The same wording replaces "fitted on training data only" for thresholds in PRD section 4.

**Commit:** `skab.json`, `manifest_hashes.json` and the documentation.

## TAT-22: FD001 manifest

1. Claude asks Ganesh to predict the per-split counts and how the three mean lifetimes will compare.
2. Ganesh runs the script, updates `manifest_hashes.json`.
3. Claude checks as in TAT-21.

**Commit:** `cmapss_fd001.json` and `manifest_hashes.json`.

## Not in this ticket

The standardization itself, windowing, and any detector or model. Stage 1 will have to decide how to handle a sensor with zero spread in its first 100 rows, and which training rows the detector learns from.

## Commits (Ganesh makes them)

- `TAT-19: Plan: add split manifests plan`
- `TAT-20: Splits: add manifest builders, validator and tests`
- `TAT-21: SKAB split: freeze manifest and record split decisions`
- `TAT-22: FD001 split: freeze manifest`

## Resolved questions (2026-12-08)

Plan approved, including SHA-256 ordering and `.gitattributes`.

1. FD001 test engines are not listed; `final_test` records the two file names and their SHA-256. (Added after approval of the draft.)
2. The extra CLAUDE.md sentence is added, and the three roles are made explicit.
3. TAT-21 (#24) is the SKAB manifest, TAT-22 (#25) the FD001 manifest.
4. Ganesh writes the seed down before running and keeps the first result.

## Open questions

1. **FD001 calibration engines** are a fourth role that the three roles above do not name. Proposed addition for TAT-21: "FD001 calibration engines: conformal calibration only."
