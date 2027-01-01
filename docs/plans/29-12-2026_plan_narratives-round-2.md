# Plan: narratives, round 2 (TAT-89)

Parent: TAT-89 Narratives round 2 (#121). TAT-88 Narrative endpoint (#119) now sits under it. Sub-ticket IDs for the rest are created by Ganesh after this plan is approved; below they are numbered S1 to S6 and carry the IDs below (assigned 29 Dec 2026).

**Status: version 3, approved by Ganesh on 29 Dec 2026 with the answers recorded under "Answers" below. No code before Ganesh says "next" for S1.** Committed under TAT-89.

Read first: `docs/plans/28-12-2026_plan_narratives.md` (round 1: the checker's rules, the TAT-87 rule, the rubric, plan versions 1 to 13), `reports/stage4_validation_narratives.md` (round 1's result: H4.2 not supported, narrative half of the Stage 4 exit FAIL), the decision rows of 29 Dec in `docs/decisions.md`.

## Goal

Round 1 showed that the checker lets through narratives the rubric calls inconsistent (catch rate 0.591 against 0.90 needed; 9 of 20 sampled accepted narratives labelled inconsistent). Round 2 patches the three causes Ganesh identified (an importance called a contribution, "current" read as a word, a base value called a "recent average"), re-tests on fresh points under the same rules, and **then stops**: one round only. If it passes, narratives ship with the LLM as an opt-in mode and the template as the default. If it fails, Stage 4 closes with the template alone and no code path calls Ollama.

## Frozen decisions (Ganesh, 29 Dec 2026)

1. **Patch, not slot-filling** (slot-filling leaves H4.2 little to test and does not fix role errors). Drop sensor importances from anomaly evidence; rename "current" to "motor current"; add checker rule (a); rule (c) with the full SKAB vocabulary anywhere; rule (b) narrowly: the base value's number in the same sentence as "recent". All rules are developed and checked on the development set only. Round 1's labelled narratives may motivate a rule but never count as its test.
2. **Fresh points:** 60 alarms (at most 10 per file) from runs with no round-1 evaluation alarm, excluding `other/10`; 80 RUL cuts on the 16 round-1 evaluation engines, 5 each, at least 7 cycles from any round-1 cut on that engine (changed from 10, version 3). The report states that these RUL cuts are correlated with round 1's engines. Labels: 40, 20 per arm, as before.
3. **A script proposes `data/splits/narrative_round2_points.json`** (seeded; tests for no overlap with round-1 points and for the 7-cycle distance). Ganesh runs it, checks it and commits the file.
4. **Budget:** up to 2 prompt versions (v5, v6) on the development set, regenerated with all three models per version; one checker fix round, then the checker is frozen with a new hash pin; the model is chosen by the same rule as in round 1.
5. **Same rubric and pass rules as round 1.** The checker and the prompt are frozen before any round-2 evaluation narrative is generated.
6. **Stopping rule: one round only.** TAT-88: if round 2 passes, template default and LLM mode opt-in; if it fails, template-only with no Ollama call.
7. **Second rater optional:** only a fresh claude.ai chat given the sample file alone, before anyone sees Ganesh's labels.

## Data roles

- **Development set (unchanged):** the 45 points of round 1 (20 RUL cuts of the 4 smallest validation engine ids, 7, 8, 10 and 17; 25 alarms of `other/10`). Prompts, rules and the model are developed and chosen here. These points have no hand labels.
- **Round-2 evaluation set (fresh, 140 points):** from the validation files and engines only; defined in section 1. Generated only after the checker, the prompt and the model are frozen. Neither Claude nor Ganesh reads these narratives before Ganesh labels the blind sample.
- **Burned for design:** round 1's 140 evaluation narratives and its 40 labels. They motivate rules; they are never used as a test of a rule or reported as a round-2 result. A checker tuned to catch them would score perfectly on them, which proves nothing.
- **Not touched:** test files (FD001 test, SKAB test), FD001 calibration engines, `data/splits/` (Ganesh only). No test data appears in any code path (the source scan in `tests/test_final_test.py` covers new files).

## 1. The fresh points (counts are from validation data, unreproduced until Ganesh reruns the script)

**Anomaly alarms.** The 7 validation files have 3,494 alarms in 428 runs (a run is a maximal stretch of consecutive scored positions at or above the threshold). Round 1 used 25 alarms of `other/10` (development) and 10 alarms in each of the other six files. In the six files, 331 of 359 runs contain no round-1 evaluation alarm, holding 1,256 alarms:

| File | Runs | Runs without a round-1 evaluation alarm | Alarms in them |
| --- | --- | --- | --- |
| other/12 | 40 | 39 | 55 |
| other/8 | 75 | 67 | 358 |
| valve1/0 | 29 | 24 | 218 |
| valve1/14 | 69 | 66 | 150 |
| valve1/9 | 32 | 29 | 227 |
| valve2/2 | 114 | 106 | 248 |

Draw rule (fixed before any narrative exists): for each of the six files, in sorted order, take its runs with no round-1 evaluation alarm, draw 10 of those runs without replacement, and in each chosen run one alarm uniformly. That gives 10 alarms from 10 different runs per file, 60 in all, so no two fresh alarms are neighbours of each other or of a round-1 alarm. All draws are SHA-256 of `seed:file:j` mapped to a range (the `cuts.py` method, independent of numpy and Python versions). If a file had fewer than 10 free runs it would contribute fewer, and the script prints this; none does.

**RUL cuts.** The 20 validation engines have lifetimes 137 to 362 (median 199). A cut is any cycle from 30 (`MIN_HISTORY`) to the lifetime. Round 1 used 5 per engine (100 in all). Unused valid cycles: 2,718 on the 16 round-1 evaluation engines, 771 on the 4 development engines (3,489 in all). Draw rule: for each of the 16 evaluation engines, take the cycles from 30 to the lifetime that are at least 7 cycles away from every round-1 cut on that engine (|c - c_old| >= 7; 10 in version 2, see Changes), cut the integers 30..lifetime into 5 consecutive strata exactly as in `cuts.py` (`stratified_uniform`), and draw one allowed cycle uniformly in each stratum, so the five cuts are strictly increasing and spread over the engine's life. If a stratum has no allowed cycle (at distance 10 this happened: engine 57, stratum 1; see Changes, version 3), the script stops and names the engine; Ganesh decides, and the plan changes.

The development engines (7, 8, 10, 17) get no fresh cuts, so development and evaluation stay separate. The fresh cuts are on the same 16 engines as round 1's: **correlated with round 1**, which the report says.

**File** `data/splits/narrative_round2_points.json` (Ganesh commits it and adds its SHA-256 to `data/splits/manifest_hashes.json`; the script has `--dry-run`, which Claude may run, and `--write`, which only Ganesh runs; with neither flag it exits with an error; tests never write into `data/splits/`): dataset name, version, seed, protocol (the two draw rules and the 10-cycle distance (changed to 7 cycles, plan v3; see decisions.md)), the SHA-256 of the files the draw depends on (`cmapss_fd001.json`, `cmapss_fd001_cuts.json`, `skab.json`, `configs/iforest.json` and the model manifest digest, because an alarm depends on the anomaly model and its threshold), the round-1 evaluation alarm positions it avoided, `rul: {unit: [cycles]}` and `anomaly: {file: [positions]}`.

## 2. What changes, and what does not

**Evidence (anomaly only):** `top_sensors` (the sensor importances) is removed. RUL evidence is unchanged (its `top_sensors` values are contributions in cycles). The SKAB sensor `current` is named `motor_current` in the evidence, the template and the prompt, so it is written "the motor_current sensor" or "the motor current sensor" (the checker already treats underscores, spaces and hyphens alike). The change is in the narrative layer only: the API, the stored explanations and the faithfulness reports keep the column name `current`.

**Modules change in place (Ganesh, Q3); round 1 is reproduced from a git tag.** There are no `*_round2` modules, no `rounds.py` registry and no `--round` option. `evidence.py`, `template.py`, `prompt.py`, `checker.py`, `selection.py`, `evaluation.py`, `report.py`, `config`/`narrative_config.py` and the scripts are edited where round 2 needs it. Round 1 is reproduced from the tag **`stage4-narratives-r1`**, which points at commit `2f8f2b8` (the merge of PR #120; the tag is annotated, so `git rev-parse` on the tag gives the tag object `68b3467`, not the commit). The reproduction command goes into `docs/decisions.md` and the README (S2 writes it; no metrics beside it):

```
git worktree add ../telltale-r1 stage4-narratives-r1
cd ../telltale-r1
# models/ and data/raw are gitignored: point at the main folder's copies
TELLTALE_MODELS_DIR=<main>/models TELLTALE_RAW_DATA_DIR=<main>/data/raw uv run python scripts/check_dev_narratives.py
TELLTALE_MODELS_DIR=<main>/models TELLTALE_RAW_DATA_DIR=<main>/data/raw uv run python scripts/eval_narratives.py --print-report
```

What this means for HEAD:
- Round-1 **data files stay committed as records** and are never edited: `llm_cache/eval/narratives.jsonl`, `configs/narrative.json`, `data/labels/narratives_validation*.json`, `reports/narrative_label_sample.json`, `reports/narrative_label_key.json`, `reports/stage4_validation_narratives.md`.
- Round-2 outputs get `_round2` file names (section 4). The shared path constants in the config module change accordingly (a round-2 cache path, config path, label path, report path), and the scripts read the round-2 ones.
- Tests pinned to round-1 behaviour are **retired or rewritten at HEAD**, each named in the sub-ticket that breaks it: the round-1 checker hash pin (replaced by the round-2 pin when the checker is frozen, S3), the committed-cache table test of `test_narrative_selection.py` (S4), the tests of the round-1 report text and label-sample files (S5), and `test_llm_cache_contents` on the old anomaly evidence shape (S2). Their round-1 versions remain at the tag, where they still pass. A test is never deleted without being listed in the sub-ticket's file list and its commit message.
- The checker hash pin moves to the round-2 checker when it is frozen (S3); between S2 and S3 the pin test is marked as expected to change and is not skipped silently (the plan's S3 says how).

**Checker round 2** = round 1's ten rules, unchanged in logic, plus:
- **(c) widened `name`:** every SKAB sensor name (the eight: `accelerometer1_rms`, `accelerometer2_rms`, `motor_current`, `pressure`, `temperature`, `thermocouple`, `voltage`, `volume_flow_rate_rms`) counts as a mention **anywhere in the text**, case-insensitive, with underscores, spaces and hyphens equivalent ("volume flow rate RMS"), whether or not the word "sensor" is next to it. A mention of a name not in the evidence is a `name` violation. Side effect, intended: a bare "pressure" is now a recognised mention, so round 1's known false rejection ("the recent average pressure") goes away and `statistic` and `direction` see more sentences. Risk: a generic use of "temperature" or "pressure" in running text is rejected; the development run counts how often.
- **(a) new rule `unlisted`:** a sentence that names exactly one evidence sensor and says it raises or lowers the output (the `direction` rule's verb list) is a violation if that sensor has no listed feature (for RUL also no `top_sensors` entry). A sensor that appears only in `deviation.outside` or not at all cannot be said to raise or lower the score. Sentences naming several sensors stay unchecked and are counted.
- **(b) new rule `base`:** a sentence that contains the word "recent" and a number that matches the base value (`base_cycles` or `base_score`) is a violation (the base value called a recent average). Narrow, as decided. Known false-rejection risk: "The recent average of sensor_4 raises it by 8.8 cycles, while the model's average prediction is 103.9" is one sentence containing both. The development run counts these; the single fix round may narrow the rule (to the clause), never widen it.

`RULE_IDS` grows from 10 to 12 (`unlisted`, `base`); report tables follow it. A checker change after the freeze is a recorded change and needs a new sample, as in round 1.

**Prompt round 2** (`prompt.py`, edited in place; versions v5 and v6; v4 stays at the tag): v5 starts from v4's text with the importance sentence removed, the "motor_current" naming, and nothing else; v6 is made only if the frozen checker's pass rate on the development set says v5 is poor, and changes only what the development narratives show. The fixed prefix `Evidence (JSON):` is unchanged.

## 3. Order of events (so nothing is tuned on the evaluation set)

1. Points file proposed, checked and committed by Ganesh. Nothing is generated from it yet.
2. Evidence, template and prompt v5 written and tested.
3. Development set (45 points) narrated with v5 by all three models (Ganesh runs Ollama).
4. Checker round 2 written (tests on hand-written good and bad narratives, including the round-1 mistakes as hand-written cases); run over the v5 development narratives; **one fix round**, each fix logged with the narrative that prompted it; checker frozen with a new hash pin (`tests/test_narrative_checker_frozen.py`, rewritten to pin the round-2 `checker.py`).
5. If the frozen checker's pass rate on v5 is poor, prompt v6 is written and the development set is narrated again with all three models. The checker is not touched.
6. Selection: the (prompt version, model) pair with the most checker passes on the 45 development points among v5 (and v6), ties to the later prompt (round 1's rule, rewritten here before the run). The round-1 versions v2 to v4 are not candidates: their anomaly evidence has a different shape, so their development entries are not comparable. The pair is written to `configs/narrative_round2.json` (round 1's `configs/narrative.json` stays as the record). Prompt, model and checker are now frozen.
7. Only then: the fresh 140 points are narrated (`narrate_eval.py`, which now reads the round-2 points file, config and cache); the blind sample is drawn; Ganesh labels; the report is written; Ganesh reproduces it.

## 4. The round-2 evaluation (same rules as round 1, restated)

- **Primary model only** for the sample, H4.2 and the exit; the other two models are context, reported in a separate table, never used for a choice.
- **Metrics:** raw violation rate (per kind, total, Wilson and cluster bootstrap over engines and files), rule counts, unchecked sentences, fallback share, cut-offs; blind sample of 40 (20 uniformly from the rejected, all of them if fewer than 20, and 20 from the accepted, seed 2026) in a file with only id, evidence and narrative and no verdict; a separate key file; labels `consistent`, `inconsistent`, `unsure` (note required) by **the round-1 rubric, unchanged** (rubric version 3 with its final clauses); false rejection, false accept, catch rate with Wilson intervals; `unsure` excluded from all rates.
- **H4.2** supported only if the raw violation rate is at least 5% and, with at least 10 narratives labelled inconsistent, the checker rejected at least 90% of them; fewer than 10 inconsistent labels gives "inconclusive". If the raw rate is below 5%, that half is "not supported for this model": the narrator did not misstate often enough to need the checker, which is a result.
- **Narrative half of the Stage 4 exit:** PASS only if every published narrative (accepted text or template) passes the checker and none of the 20 sampled accepted narratives is labelled inconsistent by Ganesh.
- **Labels:** `data/labels/narratives_round2_validation.json`, Ganesh only. They are final when committed: **no corrections after seeing a second rater** (round 1 had a correction round; round 2 does not). Any second rater is a fresh claude.ai chat given the sample file alone, rating before anyone sees Ganesh's labels; its file and conditions are committed; agreement is reported on Ganesh's labels.
- **Files:** `llm_cache/eval/narratives_round2.jsonl` (committed), `configs/narrative_round2.json`, `reports/narrative_round2_label_sample.json`, `reports/narrative_round2_label_key.json`, `reports/stage4_validation_narratives_round2.md` (exclusive create, last), MLflow experiment `stage4-narratives-round2`.
- Neither Claude nor Ganesh reads a round-2 evaluation narrative before the labels exist. Round 1's report is not edited. No number goes into README or docs before Ganesh reproduces it.

## 5. Stopping rule and what ships

One round only; there is no round 3. After the round-2 report:
- **Pass (both H4.2 handled as above and the narrative half PASS):** TAT-88 builds the endpoint with the template as the default (`TELLTALE_LLM_MODE=off`) and the LLM as an opt-in mode (`cache`, `ollama`), with the checker and the fallback as in the round-1 design.
- **Fail:** the Stage 4 exit is recorded as **"faithfulness met, narrative half not met"**, with a waiver in `docs/decisions.md` like Stage 2's, and Stage 5 proceeds. Stage 4 closes with the template as the narrative. TAT-88 builds a template-only endpoint: the response has `source: "template"`, no LLM client exists in the endpoint, and no Ollama call is possible. The LLM code stays in the repository as evaluated research code, and the README says what the evaluation found.

## Sub-tickets: files, approach, tests

Sub-tickets are one branch's units of work; I stop after each, list the files and suggest a commit message. `[core]` means the learning loop applies (concept brief, prediction before a run, walk-through, change-and-predict, explain-back).

### S1 = TAT-90 (#122): Fresh evaluation points  [core]
- `src/telltale/narrative/round2_points.py` (the two draw rules, run finding, exclusions, the file writer and reader with validation), `scripts/propose_round2_points.py` (reads validation data and models, prints counts first; `--dry-run` prints the proposal and writes nothing, Claude may run it; `--write` creates the file in `data/splits/` exclusively, Ganesh only; neither flag is an error), `points_of` in `round2_points.py` (the round-2 loader). Ganesh adds the file's hash to `data/splits/manifest_hashes.json`.
- Tests: the recorded hash in `manifest_hashes.json` matches the file (skipped until the file exists, then required); the alarm draw gives at most 10 per file, one alarm per run, never `other/10`, and never a run holding a round-1 evaluation alarm; the RUL draw gives 5 strictly increasing cuts per evaluation engine, each in its stratum, each at least 10 cycles (changed to 7 cycles, plan v3; see decisions.md) from every round-1 cut, none on a development engine; a stratum with no allowed cycle raises and names the engine; the draw is deterministic and does not depend on the order of the inputs; a fresh point is never a development or round-1 evaluation point (round-1 sets rebuilt from the committed cuts file and, with the models and data present, from the source; skipped without them); the committed file, once there, has the documented keys and records the hashes of its inputs; the script writes nothing by default and nothing into `data/splits/` in tests; the source scan.
- Learning loop: prediction of the counts the script prints (runs available per file, strata sizes) before it runs.

### S2 = TAT-91 (#123): Evidence, template, prompt v5 (in place), round-2 paths and the reproduction note  [core]
- Edited in place: `src/telltale/narrative/evidence.py` (anomaly evidence without `top_sensors`, `motor_current`, its shape and `check_evidence`), `template.py`, `prompt.py` (v5; `PROMPT_VERSION`, system text, hash), the config module (round-2 cache, config, label, report paths), `scripts/narrate_dev.py` (writes the round-2 cache). `docs/decisions.md` and `README.md` get the round-1 reproduction command (no metrics).
- Tests: the anomaly evidence has no `importance` anywhere and refuses a dict that has one; `motor_current` appears and `current` does not; RUL evidence is unchanged; the template states the same facts and still passes the checker (the round-1 checker until S3); the prompt takes the evidence only and has no path or environment value; the prompt hash changes when any word changes. Retired or rewritten here: `test_llm_cache_contents` (old anomaly shape in the round-1 cache; it reads the round-1 cache at its own path with the old shape, or is rewritten for the round-2 cache), and the evidence, template and prompt tests that pin the old anomaly shape or the v4 hash. Round-1 reproduction is checked by Ganesh at the tag, not by a test at HEAD.
- Learning loop: concept brief; `--no-llm` output shown before any LLM run; Ganesh predicts how the rejection count moves.

### S3 = TAT-92 (#124): Checker round 2, development run and freeze  [core]
- `src/telltale/narrative/checker.py` edited in place (widened `name`, `unlisted`, `base`; `RULE_IDS` of 12), the checker tests extended (good and bad hand-written narratives for every rule, including round 1's mistakes as hand-written cases; the template passes; mutating a number or a name breaks it; blind spots tested as accepted), `tests/test_narrative_checker_frozen.py` rewritten to pin the round-2 `checker.py` hash when frozen (the old pin, `9dccb482…`, lives at the tag), `scripts/check_dev_narratives.py` (round-2 cache). Until the freeze, the old pin test is replaced in the first S3 commit by one that checks only that `checker.py` defines the 12 rule ids, and the freeze commit adds the hash.
- Procedure: write; run once over the v5 development narratives (all three models); report rejected and accepted, counts per rule, how many of (a), (b), (c)'s rejections look like false rejections, and examples; **one fix round**, each fix logged with the narrative that prompted it; freeze with the hash test.
- Learning loop: Ganesh predicts, before the run, which new rule fires most and whether any rejects a narrative he would call consistent; change-and-predict on one rule.

### S4 = TAT-93 (#125): Round-2 development (prompt v6 if needed), selection and freeze  [core]
- `scripts/select_narrative_model.py` (now reads `llm_cache/eval/narratives_round2.jsonl`, the development prompts and the checker; writes `configs/narrative_round2.json` exclusively), `prompt.py` (v6 only if needed), `tests/test_narrative_selection.py` (candidates are v5 and v6 only; ties to the later prompt; a prompt that is not the one in `prompt.py` is refused). Retired here: the committed-cache table test of round 1 (`test_the_committed_cache_gives_the_reproduced_table_and_the_chosen_pair`); a round-2 version replaces it once Ganesh has reproduced the round-2 table.
- Procedure: Ganesh runs the development narration for v6 if made; the selection script applies the rule; Ganesh reproduces its table; the config is committed; prompt, model and checker are frozen. Nothing from the fresh set is generated before this.
- Learning loop: prediction of the pass counts per pair before the selection script runs.

### S5 = TAT-94 (#126): Round-2 evaluation  [core]
- `scripts/narrate_eval.py` (Ollama; reads the round-2 points file; refuses unless the round-2 config exists and pins the prompt in `prompt.py` and the digests match; prints the fresh counts before generating; prints no text), `scripts/eval_narratives.py` (replay only: metrics, `--draw-sample`, `--show-labels`, `--write-report`, now on the round-2 files), `src/telltale/narrative/evaluation.py` and `report.py` (round-2 file names and wording, the statement about correlation with round 1's engines, the label-production statement including a second rater's conditions), the labels and report tests rewritten for the round-2 files (the round-1 report and label-sample tests are retired here; the files stay as records).
- Procedure: narrate the fresh 140 points (all three models, unless Ganesh limits it: open question 6); metrics printed; Ganesh predicts first; the sample is drawn once; Ganesh labels blind; an optional blind second rater; the report is written and Ganesh reproduces it.
- Learning loop: Ganesh's predictions before the run (raw violation rate, which rule fires most, rejected count) and before the verdicts (catch rate); explain-back on why the same rubric and pass rules are kept and why no corrections follow.

### S6 = TAT-88 (#119): Narrative endpoint  [core]
- Built last, in the variant the round-2 result decides (section 5). Common part: `src/telltale/serving/narrate.py` (evidence from the explain results, the template), `services/api/telltale_api/schemas.py`, `main.py`: `POST /predictions/{id}/narrative` and `POST /anomaly/runs/{id}/narrative` with the explain endpoints' request body, checks and error order; nothing is stored. Response: `source`, `narrative`, `fallback_reason`, the evidence object. **If round 2 passes:** setting `TELLTALE_LLM_MODE` (`off` default, `cache`, `ollama`), the checker on every LLM text, fallback to the template on rejection, timeout or unavailability with HTTP 200, the rejected text appearing nowhere in the response. **If it fails:** no LLM setting and no client in the endpoint.
- Tests (synthetic world): the template response for both endpoints; same codes and order of errors as explain; nothing written; for the pass variant the fake-client cases of the old design (accepted text, rejected text replaced and absent from the response, unavailable, timeout, replay hit and miss, never called when `off`); for the fail variant a test that the endpoint module imports nothing from `llm.py` and no network call is possible.
- Docs: README API section and limitations (what round 1 and round 2 found), `docs/decisions.md` rows, PRD Stage 4 "Changes during this stage" lines for TAT-83 to TAT-89.
- Learning loop: concept brief; prediction of `source` and `fallback_reason` for three calls.

## Order of work

S1, S2, S3, S4, S5, S6, one at a time; I stop after each, list the files, suggest a commit message and wait for "next". Ollama is needed in S2 (development narration), S4 (v6) and S5 (generation). S1 and S3 need none. Numbers I print are unreproduced until Ganesh reruns them.

## Answers to the open questions (Ganesh, 29 Dec 2026)

1. **Alarm draw:** yes, one alarm in each of 10 chosen free runs per file.
2. **Rename:** `motor_current` in the narrative layer only (default taken); the API, stored explanations and faithfulness reports keep `current`.
3. **Structure:** change the modules in place; no `*_round2` modules, no registry, no `--round`. Round 1 is reproduced from the tag `stage4-narratives-r1` (commit `2f8f2b8`, pushed); the command is under "Modules change in place" and goes into decisions and the README. The checker hash pin moves to the round-2 checker when it is frozen.
4. **Rule (b) scope:** same sentence; the fix round may narrow it to the clause, never widen it (default taken). Rule (c)'s cost, rejecting a generic "temperature" or "pressure", is accepted (default taken).
5. **New rule ids:** `unlisted` and `base`, 12 rules in all (default taken).
6. **Round-2 generation:** all three models on the fresh 140 points; the other two are context (default taken).
7. **The points file:** hashed in `data/splits/manifest_hashes.json` (Ganesh adds the entry). Only Ganesh runs the script with `--write`; Claude may run `--dry-run` only.
8. **If round 2 fails:** the Stage 4 exit is recorded as "faithfulness met, narrative half not met", with a waiver like Stage 2's; TAT-88 ships template-only; Stage 5 proceeds.
9. **Prompt v6:** made only on Ganesh's call after he sees the v5 table; the call is logged in `docs/decisions.md` before v6 is written. No numeric threshold is fixed (default taken).
10. **Labels:** final when committed; no correction round after a second rater; disagreements are only reported.

## Changes to this plan

Version 1, 29 Dec 2026: first version, from Ganesh's seven decisions and the round-2 inputs of the same day.

Version 2, 29 Dec 2026: approved; the ten open questions answered (above). Changed by the answers: (Q3) the `*_round2` modules, `rounds.py` and `--round` are removed; modules and scripts change in place, round 1 is reproduced from the tag, round-1 data files stay as records, the checker pin moves to the round-2 checker at the freeze, and each sub-ticket names the round-1 tests it retires or rewrites; (Q7) the points file is hashed in `manifest_hashes.json`, the script has `--dry-run` (Claude) and `--write` (Ganesh), and a hash test is added; (Q8) the failure wording of the Stage 4 exit is fixed; (Q10) no correction round after a second rater (already in version 1, confirmed). Q1, Q2, Q4, Q5, Q6 and Q9 are as planned.

Version 2a, 29 Dec 2026: sub-ticket IDs recorded: S1 = TAT-90 (#122), S2 = TAT-91 (#123), S3 = TAT-92 (#124), S4 = TAT-93 (#125), S5 = TAT-94 (#126), S6 = TAT-88 (#119). No change to content.

Version 3, 29 Dec 2026 (Ganesh, before any round-2 narrative exists): **decision 2 changed, the minimum distance of a fresh RUL cut from a round-1 cut is 7 cycles, not 10.** Reason: the first `--dry-run` stopped, because at distance 10 (and 8 and 9) engine 57 (lifetime 137, round-1 cuts 47, 62, 74, 109, 129) has no allowed cycle in stratum 1 (51..72); 7 is the largest distance at which every stratum of every evaluation engine has an allowed cycle (feasibility table in the decisions row). One stratum (engine 57 stratum 1) then has only 2 allowed cycles at 7 (the next smallest has 9); the report states it. The alarm table (free runs and alarms drawn per file) is printed before the RUL draw in `--dry-run`.

Version 3a, 31 Dec 2026 (S2, TAT-91; details found while writing it, no change to a decision): (1) v4's system text has no sentence about sensor importances (the importances were in the evidence only), so v5 differs from v4 in one phrase: "the current sensor" becomes "the motor_current sensor"; the importance removal is in the evidence. (2) The round-1 checker cannot read anomaly evidence without `top_sensors` (it indexes `importance`), so S2 makes the one edit the new evidence needs in `checker.py` (`top_sensors` and `importance` read only where present) and the two tests that pin its hash are strict xfails until the S3 freeze. Rules and logic are unchanged. (3) `PLAIN_WORD_SENSORS` loses `current` (the SKAB name is now `motor_current`, which the checker matches like any other named sensor, with or without "sensor"; a bare "the current sensor" is no longer a mention). (4) `NARRATIVE_CACHE_FILE` is now `narratives_round2.jsonl`; `NARRATIVE_CACHE_FILE_ROUND1` and `NARRATIVE_CONFIG_FILE` (`narrative_round2.json`) are added. The scripts that still default to `configs/narrative.json` (`narrate_eval.py`, `eval_narratives.py`, `select_narrative_model.py`) change in S4 and S5; until then only `narrate_dev.py` and `check_dev_narratives.py` are meant to be run at HEAD. (5) Retired in S2: the importance-called-contribution blind spot (no importances now) and the round-1 cache contents check (it runs at the tag; the test now reads the round-2 cache and skips until it exists).

Version 3b, 31 Dec 2026 (S3, TAT-92; the fix round and the freeze, no change to a decision): the single fix round made two fixes, F1 (rule `base` narrowed from the sentence to the clause, allowed by decision 1, prompted by the template itself) and F2 (the negated-cause exception widened to "actual", "what", "caused" and "do/does not indicate", chosen by Ganesh on rubric rule 4; the full log is the TAT-92 row in `docs/decisions.md`). The checker is frozen: sha256 `70a6378fc88545563db0e6ae92eaffc9a4e2a78fcb5c7ec6f9c40e7f4e80b70f`. The test `test_narrative_checker_frozen.py` now pins it. F2 changes the development-set pass counts per model, and TAT-93 applies the selection rule as written.

Version 4, 31 Dec 2026 (S4, TAT-93; follows Ganesh's v6 decision of the same day, logged in `docs/decisions.md` before v6 was written): **prompt v6 is kind-specific.** `prompt.py` now holds `VERSION_TEXTS`: for each version one system text per kind of evidence (v5 has the same text for both; v6 has a RUL text and an anomaly text, each with only the glossary lines and examples of its own kind; the anomaly text's key-name example becomes `margin_over_threshold or base_score`). `prompt_sha256(version)` hashes both texts; `version_of(system)` maps a stored text to its version; `selection.py` groups development entries by version (a system text that belongs to no known version is refused), and `PairResult` carries `version`. The v5 text is kept verbatim so the round-2 development cache stays readable (a test checks every cached text maps to a version). `check_dev_narratives.py` no longer prints the per-model table unless `--by-model` is given (Ganesh, 31 Dec: no per-model counts before the selection step); `select_narrative_model.py` writes `configs/narrative_round2.json`. The selection rule is unchanged. The v5-to-v6 diff is shown to Ganesh before any regeneration.

Version 5, 1 Jan 2027 (TAT-95, wording only, after the round): the two places that still said a 10-cycle distance (section 1, the file description; S1, the tests) now note that it was changed to 7 cycles in version 3. No change to a decision.
