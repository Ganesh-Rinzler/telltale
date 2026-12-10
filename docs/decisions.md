# Decision log

Each entry: date, decision, alternatives considered, reason. Explain-back answers from the learning loop go under the stage they belong to.

## Decisions

| Date | Decision | Alternatives | Reason |
| --- | --- | --- | --- |
| 2026-12-02 | Project renamed SignalIQ → Telltale (provisional) | Headroom, Prognos, Wearline | Covers both detection and explanation |
| 2026-12-02 | SKAB for anomaly detection; NAB out of v1 | NAB, both | SKAB is multivariate (8 sensors), one anomaly per file makes clean splits; NAB is mostly univariate with its own window scoring |
| 2026-12-02 | Stage 0 (data audit, frozen splits) added | Start at stage 1 | Locks test sets before any modelling; records ground-truth ownership |
| 2026-12-02 | Claude Code writes core logic; Ganesh verifies | Ganesh writes core once (PDF) | Handoff rule; learning through prediction, walkthrough and explain-back |
| 2026-12-02 | Public GitHub repo from day one | Private until later | Visible process; nothing private in it |
| 2026-12-02 | Python 3.12 + uv | venv + pip | Lockfile gives exact reproducibility; fast |
| 2026-12-02 | ruff + pytest | — | Standard, small |
| 2026-12-02 | `main` / `dev` + ticket branches; PR per ticket into `dev`, `dev` → `main` per stage, tagged `stage-N` | Trunk-based | `main` always shows reviewed, stage-complete work |
| 2026-12-02 | Tickets `TAT-NN` on one shared counter as GitHub Issues, milestones per stage. Parent ticket = branch + PR; sub-tickets (next numbers) = commits; next parent takes the next free number | Separate counters; conventional commits; backlog.md table | Jira-style parent/sub-task traceability from commit to ticket to stage; every ID unique and ordered |
| 2026-12-02 | Commits `TAT-NN: <Short title>: <description>` using the sub-ticket ID; PRs titled with the parent; merge commits into `dev` | Squash merge | Squash would erase sub-ticket IDs from `dev` history |
| 2026-12-02 | Ganesh makes every commit; Claude Code stops after each sub-ticket and suggests a message | Claude Code commits | Every change is reviewed before it enters history |
| 2026-12-02 | Merged branches are kept, not deleted | Delete after merge | Visible record; history is complete either way with merge commits |
| 2026-12-02 | Setup milestone before stage 0: TAT-01 docs and architecture (TAT-02…05), TAT-06 project skeleton | Skeleton inside stage 0 | Stage 0 starts directly with data work |
| 2026-12-02 | MIT license for the code; datasets not committed and keep their own terms | Apache 2.0 | Simple, widely recognized; no patent concerns for a portfolio. SKAB's GPL v3.0 applies only if its data or code is redistributed, so no SKAB code is copied in |
| 2026-12-02 | Markdown PRD in `docs/PRD.md` is the master copy | Claude Doc | Work happens in VS Code; one source of truth |
| 2026-12-02 | Stage 0 dependencies: pandas, numpy | None | Data loading |
| 2026-12-03 | Stage 0 dev dependencies: matplotlib, ipykernel | None | Exploration notebooks and plots |
| 2026-12-08 | SKAB protocol C: split by file, stratified by folder (`valve1` 10/3/3, `valve2` 2/1/1, `other` 8/3/3, `anomaly-free` in train); each file standardized with its own first 100 rows, never scored; one detector trained across training files | A: split by file and learn normal from the normal rows of training files, with no per-file statistics. B: fit on each file's own normal prefix | Normal levels differ widely between files, so under A a healthy held-out file at a rare level may look anomalous. B rests each fit on one short stretch of one file. C removes each file's level and spread and still learns from many files. Cost: an exception to fitting on training data only, and it assumes every recording starts healthy |
| 2026-12-08 | SKAB standardization window and unscored prefix: 100 rows | A longer window, closer to the typical normal prefix | Conservative lower bound below the shortest normal prefix, 104 rows, so no file's window reaches its anomaly. Limitation: informed by exploring all files, including those that land in test |
| 2026-12-08 | FD001: 60 fit / 20 validation / 20 calibration, stratified by lifetime (20 bands of 5, 3/1/1 per band); official test set untouched | 80/10/10; 70/15/15; 60/15/25 or 50/20/30; cross-validation over 80 engines with 20 for calibration | Steadier model selection and calibration than with 10 or 15 engines, at the cost of fewer fitting engines; single fixed splits are simpler than cross-validation. Stratifying keeps a small split from holding mostly short or long lives |
| 2026-12-08 | Rolling and window values computed from a file's current and earlier rows only (never later rows) are model inputs, not fitted statistics. Window lengths and other settings are chosen on validation files. Anything learned once and reused (scalers, model parameters, thresholds) comes from training files, or for thresholds and settings, validation files, never test files | Leave the protocol C wording alone ("no other statistic may come from a validation or test file") | Read literally, that wording also forbids the rolling z-score baseline and windowed features. The 100-row standardization window is the separate decision above |
| 2026-12-08 | Seed 2026 for both manifests, written down before running, one run per dataset, first result kept. Assignments and hashes in [frozen-splits.md](frozen-splits.md) | Trying several seeds and keeping the most even split | Choosing a seed by how the split looks would be selection on the split itself |
| 2026-12-08 | Stage 3 coverage target: 90% | 80%; 95% | Confirms the PRD assumption. At 95%, the width from 20 calibration engines would be set by the single largest error |
| 2026-12-09 | SKAB data version (upstream commit and SHA-256 of each of the 35 CSV files) pinned in a separate committed file, `data/splits/skab_source.json`, whose own hash is in `manifest_hashes.json` | A v2 `skab.json` that carries the hashes | Keeps `skab.json` and its frozen hash unchanged. Cost: two files to keep in step, checked by a test that their file ids are equal |
| 2026-12-10 | Stage 1 dependency: full `mlflow` (3.18.1), local SQLite store at `mlruns/mlflow.db`, artifacts in `mlruns/artifacts/` (gitignored). Every run goes through `tracked_run`, which logs commit, dirty flag, frozen-file hashes and SKAB data version, refuses test-split runs without `final_test=True`, and refuses final-test runs on a dirty tree | `mlflow-skinny` (no UI); plain-file store | Full package gives the `mlflow ui` viewer. MLflow 3.18 refuses the file store unless opted out, and the PRD allows SQLite |

Answers drafted with Claude's help and reviewed by Ganesh.

## Explain-back

### Stage 0

#### TAT-14: SKAB loader

1. **Why check the header and convert types explicitly instead of trusting `pd.read_csv`?** `read_csv` accepts whatever it finds: a missing or renamed column, or a number read as text, would only fail later or give wrong results without any error. Checking at load time makes a bad file fail early, with its name and the problem, and every later step can rely on one schema.
2. **Why fill the anomaly-free file's labels with 0, and why is that not acceptable in general?** The file is the benchmark's recording of normal operation and has no label columns, so 0 states what the file is by definition and gives every file the same schema. In any other file a missing label means "unknown", and filling it with 0 would count possible anomalies as normal in both training and evaluation.
3. **Why sort `valve1/2` before `valve1/10`, and why does a fixed order matter for a split manifest?** Numeric order is what a reader expects, while plain string order puts 10 before 2. A fixed order means the same files give the same list on every run and machine, so manifests built from it have stable contents, hashes and diffs, and any seeded selection from the list can be repeated.

#### TAT-15: C-MAPSS loader

1. **Why is test RUL computed differently from train RUL?** Training engines run to failure, so the last recorded cycle has RUL 0 and each earlier row is the last cycle minus its own cycle. Test recordings stop before failure, so the true RUL at the last recorded cycle, taken from the RUL file, is added to that difference.
2. **What does the loader assume about the RUL file, and which mistakes can its checks not catch?** The file has no unit column, so line *i* is assumed to belong to the *i*-th smallest unit number. The checks cover one column, non-negative whole numbers and one line per unit. They cannot catch reordered lines, wrong values, or another file with the same number of lines.
3. **Why is RUL left uncapped, and why must the cap not be chosen on test data?** The cap is a modelling choice, so the loader returns the plain count and Stage 2 applies a cap where it is needed. Choosing the cap on test data would tune the model to the held-out engines, and the test result would no longer estimate performance on unseen engines.

#### TAT-17: SKAB exploration

1. **Why compute the sensor shift inside each file and then summarise per group?** Normal levels differ widely between files. Pooling rows would mix those differences into both the means and the standard deviation, which can hide a real shift or create a false one.
2. **Give two reasons a large mean shift may not mean the fault moved that sensor.** The sensor may be drifting with time, so rows from different parts of a recording differ anyway, as temperature and thermocouple do in the example plots. Or the normal standard deviation may be very small, so a physically tiny change looks large when measured in standard deviations.
3. **What do the differences in normal levels imply for learning "normal" from other files?** A held-out file at an operating level that training did not cover may look anomalous while it is healthy. The split has to cover the operating levels, or the method has to adapt to each file, which raises the question of what it may use from that file.

#### TAT-18: C-MAPSS exploration

1. **Why measure each sensor's trend inside each engine instead of over pooled rows?** Engines start at different levels and live for different lengths of time. Pooling mixes differences between engines with changes during one engine's life, and can hide that a sensor rises in some engines and falls in others.
2. **What does it mean for modelling that sensors 9 and 14 trend in different directions in different engines?** A single rule such as "higher means closer to failure" does not hold for them, and a pooled average or linear coefficient can partly cancel out. They may still be useful to a model that combines them with other information, which has to be tested on validation engines. The exploration does not show why the direction differs.
3. **Why does the number of calibration engines matter for split conformal coverage and interval width?** Each engine gives one calibration error, and the interval width is set by a high-ranked one. With few engines, the coverage obtained from one particular calibration set varies a lot, one unusual engine can set the width, and at a 90% target fewer than 9 engines give no finite interval.

#### TAT-20: Split manifests

1. **Why order ids by a hash of seed and id instead of shuffling the file list?** A shuffle depends on the order of the list it is given and on the random generator of the installed library version, so the same seed could give a different split after a different directory listing or a library upgrade. Sorting by SHA-256 of `"<seed>:<id>"` depends only on the seed and the id, so the same seed gives the same split on any machine and any version, and each id's position does not depend on which other ids are present.
2. **What does the validator catch that the hash does not, and the reverse?** The validator checks that a manifest is well formed: correct keys and protocol, no id in two splits, every id in the data listing present exactly once, the agreed counts per folder or split. It catches a wrong manifest on the day it is written, before any hash exists. The hash only says the file is the same as when it was frozen. It catches any later change, including one that leaves the manifest well formed, such as swapping two `valve1` files between train and test, which the validator accepts. Neither shows that the split is the right one for the protocol.
3. **Why does the script refuse before building, not only when writing?** The write already cannot overwrite a file, but a script that built the split first and refused afterwards would have shown a summary for a different seed. That would let someone try seeds until the split looks pleasing, which is selection on the split itself. Checking first means a refusal shows nothing about any alternative.

#### TAT-24: SKAB source record

1. **Why compare the hashes on disk with SOURCE.txt instead of trusting either one alone?** SOURCE.txt records the expected hashes, while the hashes calculated from the downloaded files tell us what we actually received. Comparing them verifies that the files on disk match the recorded source; trusting only one side would not detect a mismatch.
2. **What does the record's own hash protect against that the per-file hashes don't?** Per-file hashes protect the contents of the individual source files. The record's hash protects the source record itself: it detects changes to metadata such as the upstream commit, file list or recorded hashes, even if the underlying files haven't changed.
3. **Why is a separate skab_source.json weaker than a v2 skab.json, and why accept that?** A separate source record is not cryptographically bound to the split manifest. Someone could change the source record without changing the split manifest's hash, so we lose a direct guarantee that the split was created from that exact recorded source. We accept this separation to keep source provenance independent of split assignments, with the source record's own hash providing an integrity check.

#### TAT-25: Strict manifest tests

1. **Why should a missing frozen manifest fail instead of skip, while a missing raw-data folder may skip?** A frozen file is part of the repository and every checkout has it, so its absence means something was deleted or never committed. A skip would let the run stay green exactly when the protection is gone. Raw data is deliberately not in the repository, so a fresh clone without it is a normal state. Skipping there says "this check could not run", and the reason names the missing files.
2. **What does the rebuild test catch that the hash test can't, and the reverse?** The hash only says the file is unchanged since it was frozen. It cannot say the file was ever the right output of the stored seed, protocol and builders. The rebuild test catches a manifest that does not follow from those, and a builder change that would now give a different split. It does not notice a manifest edited together with its own `created` or `seed` values so that the rebuild still agrees, and it cannot run without raw data. The hash notices any change to the bytes, including that one, and always runs.
3. **Why does the FD001 rebuild take the test-file hashes from `SOURCE.txt` instead of hashing `test_FD001.txt` directly?** The rebuild needs only the training lifetimes and the two recorded hashes. Reading them from `SOURCE.txt` means the rebuild never touches the test files at all. A separate test already checks the test files' bytes against the manifest hash.
