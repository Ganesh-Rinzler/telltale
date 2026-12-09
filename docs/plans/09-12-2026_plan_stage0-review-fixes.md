# Plan: Stage 0 review fixes (TAT-23)

Parent: TAT-19 (branch `TAT-19-frozen-split-manifests`). Sub-ticket TAT-23, in three parts: TAT-24, TAT-25, TAT-26. Parts run in order; after each I stop, list files, suggest a commit message and wait for "next".

## Goal

Close the Stage 0 review findings without touching the frozen files `data/splits/skab.json` and `data/splits/cmapss_fd001.json`:

1. Pin the SKAB data version (commit and per-file SHA-256) in a committed file.
2. Make the frozen-manifest tests fail, not skip, when a manifest is missing; add a rebuild test.
3. Fix stale docs and carry two Stage 1/2 notes into the PRD.

I never write to `data/splits/`. Ganesh runs the script that writes `skab_source.json` and edits `manifest_hashes.json`.

## TAT-24: Pin SKAB data version (core, learning loop)

**Files**
- `src/telltale/data/skab_source.py` (new): build, validate, read and hash the source record.
- `scripts/make_skab_source.py` (new, thin): writes `data/splits/skab_source.json` once; refuses to overwrite; prints the SHA-256 for `manifest_hashes.json`.
- `tests/test_skab_source.py` (new): synthetic-fixture tests, plus checks on the real file.
- `docs/decisions.md`: one new row.

**File format** (`data/splits/skab_source.json`, LF endings, covered by the existing `.gitattributes` rule):

```json
{
  "dataset": "skab",
  "version": 1,
  "source": "https://github.com/waico/SKAB",
  "commit": "<40-hex SHA>",
  "files": { "anomaly-free/anomaly-free": "<sha256>", "other/1": "<sha256>", "...": "..." }
}
```

File ids are the same ids as in `skab.json` (no `.csv`), sorted with `file_sort_key`.

**Approach**
- `build_skab_source(data_dir)`: list files with `list_skab_files`; hash each CSV's bytes (never parsed, so no sensor values or labels are read); read `source` and `commit` from `data/raw/skab/SOURCE.txt`.
- It also reads the hashes that `SOURCE.txt` recorded at download time and refuses if any file's current hash differs (a file changed after download).
- `validate_skab_source(record, expected_ids=None)`: exact key set, `dataset == "skab"`, `version == 1`, source is a URL string, commit is 40 lowercase hex, every hash is 64 lowercase hex, ids well formed; with `expected_ids`, an exact match.
- `write_skab_source(record, path)`: validate, then open with mode `"x"` (never overwrites), LF line endings, same style as `write_manifest`.
- The upstream URL and commit come from `SOURCE.txt`, which the pinned download script wrote. Reason: `src/` cannot import from `scripts/`, and the record should state what was actually downloaded.
- Script flow follows `make_splits.py`: refuse first if the target exists, then build, write, print summary and hash, and say "add this to `manifest_hashes.json`". It does not write that file.

**Tests** (synthetic data in `tmp_path`, except the three marked real)
- Build gives the right ids, hashes and commit; ids sorted; refuses on a hash mismatch against `SOURCE.txt`; refuses when `SOURCE.txt` lacks the commit or a file.
- Validator rejects: extra or missing key, bad commit, bad hash, wrong ids.
- Write never overwrites; script refuses on a second run and prints the hash.
- Real: `skab_source.json` hash equals the entry in `manifest_hashes.json`.
- Real: its ids equal the ids in `skab.json` (exact set equality).
- Real: when raw data is present, every downloaded file's SHA-256 equals the record. Skips only if raw data is absent, with a reason.

**Decision row** (`decisions.md`, 2026-12-09): SKAB data version pinned in a separate committed file `skab_source.json` instead of changing the frozen manifest. Alternative: a v2 `skab.json`. Reason: keeps `skab.json` and its hash unchanged.

**Learning loop**: concept brief first. Before Ganesh runs the script: ask for a prediction (number of files, what happens on a second run, whether the hash equals any hash in `SOURCE.txt`). Afterwards: walkthrough, one parameter to change with a predicted effect, and 2–3 explain-back questions for `decisions.md`.

## TAT-25: Strict manifest tests (core, learning loop)

**Files**
- `tests/test_split_manifests.py` (edit).
- `src/telltale/data/splits.py`: no change expected. The rebuild helper lives in the test file.

**Approach**
- Replace `pytest.skip` on a missing file with a failing assertion. Covered: `skab.json`, `cmapss_fd001.json`, `skab_source.json` and `manifest_hashes.json`. A shared `FROZEN_FILES` list, and one test that each exists, so a deletion fails with the file name.
- Hash test is parametrized over all three frozen files plus the check that `manifest_hashes.json` has no extra or missing keys.
- Rebuild tests (skip only if raw data is absent, with a reason):
  - SKAB: `build_skab_manifest(list_skab_files(raw), seed, created)` from the stored `seed` and `created`, assert equal to the committed manifest.
  - FD001: lifetimes from `load_cmapss("FD001", "train")` through `engine_lifetimes` (training file only); `final_test` from `read_source_hashes` on `SOURCE.txt` (hashes only, no test file is opened); assert equal.
- The rebuild uses the builder's own protocol constants; `validate_manifest` already checks they equal the stored protocol block, and the equality test covers it.
- Remaining raw-data skips (listing test and final-test-file hash test) stay, with clear reasons. With raw data present, none skip.

**Tests on the tests**: a `tmp_path` check that the "missing file" helper fails rather than skips, using a monkeypatched `SPLITS_DIR`.

**Learning loop**: concept brief; prediction before the first run (including: what should happen if `skab.json` is renamed?); walkthrough; one change to try (change the seed in a temporary copy and predict which test fails); explain-back questions.

## TAT-26: Stage 0 docs fixes (boilerplate)

**Files**
- `docs/stage0-findings.md`: keep the pointer line at the top of Implications; make ticket references read "decided in TAT-21 and TAT-22, parent TAT-19" (line 5 and the pointer line).
- `README.md`: status line becomes "Stage 0 complete, pending release"; quickstart gains `scripts/download_skab.py`, `scripts/download_cmapss.py`, `scripts/make_splits.py` and `scripts/make_skab_source.py` as they exist; Data section no longer says scripts "will be" added. No metrics.
- `docs/decisions.md`: one line above the Explain-back section: "Answers drafted with Claude's help and reviewed by Ganesh."
- `docs/PRD.md`: a short "Carried over from the Stage 0 review" list in Stage 1: a minimum-spread guard for the 100-row standardization (set on training and validation files); in Stage 2, a final-scoring-only entry point for FD001 test data. Also bump "Last updated".

Not in this ticket: any "Stage 1 notes" in `docs/plans/`.

## Final check

`uv run ruff check .` and `uv run pytest -rs`, output shown. With raw data present there should be no skips.

## Open questions

1. **Commit prefix.** CLAUDE.md says commits carry the sub-ticket ID being worked on; your instruction says "TAT-23:". I will use `TAT-23:` as instructed unless you want TAT-24, TAT-25 and TAT-26 for the three parts.
2. **Pointer line wording.** Currently "Decided in TAT-19: SKAB protocol C, FD001 60/20/20 by lifetime…". I would change only the ticket reference to "Decided in TAT-21 and TAT-22 (parent TAT-19)" and leave the rest. OK?
3. **Script name.** `scripts/make_skab_source.py` as a separate script, rather than a flag on `make_splits.py`, because that script requires a seed and the source file has none. OK?
4. **Where hashes come from.** The record's hashes are computed from the files on disk and cross-checked against `SOURCE.txt`, which is untracked. The commit and URL come only from `SOURCE.txt`. If it is missing, the script fails and tells you to run the download script.
