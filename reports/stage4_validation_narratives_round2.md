# Stage 4, round 2: narrative consistency, validation data

Numbers below are computed from `llm_cache/eval/narratives_round2.jsonl`, the frozen checker and Ganesh's label file. They count as reproduced only after Ganesh reruns `scripts/eval_narratives.py` and gets the same numbers.

Validation files only; no test file was read or scored. Hand labels are Ganesh's. Round 1's report (`reports/stage4_validation_narratives.md`) is unchanged; its code is reproduced from the tag `stage4-narratives-r1`.

## What was evaluated

- Evaluation set: 80 FD001 validation cuts (16 engines) and 60 SKAB validation alarms (6 files), from `data/splits/narrative_round2_points.json` (sha256 `17323cc42337...`). None is one of the 45 development points or one of round 1's 140 evaluation points.
- **The fresh RUL cuts are on the same 16 engines as round 1's, so they are correlated with round 1's.** Each is at least 7 cycles from every round-1 cut on its engine (7, not the 10 first planned: at 10, one stratum of one engine had no allowed cycle; decisions.md, 2026-12-31). The fresh alarms are in runs (stretches of consecutive alarmed rows) with no round-1 evaluation alarm, one alarm per run, up to 10 per file.
- RUL strata with the fewest allowed cycles (engine, stratum, allowed cycles): (57, 1, 2), (57, 3, 9), (57, 4, 9).
- Primary model: qwen3:4b-instruct-2507-q4_K_M (letter A), prompt v6 (prompt sha256 `90c6dc496985...`), weights digest `0edcdef34593...`, temperature 0, seed 2026, one draw per point. Chosen on the development set by the pass rate of the frozen checker (the rule fixed before the run; decisions.md). The choice of the checker's negated-cause exception (F2) was made on rubric rule 4 after per-model counts had been seen; the primary model's lead on the development set partly rests on it (decisions.md, TAT-92).
- Checker: `src/telltale/narrative/checker.py`, round-2 version, frozen, sha256 `70a6378fc885...`.
- The blind sample, the H4.2 metrics and the exit use the primary model only. The other two models are context and were never used for a choice.

## How the labels were produced

- Ganesh labelled 26 narratives of the primary model (6 drawn uniformly from the 6 rejected (all of them if there are fewer than 20), 20 from the accepted, seed 2026), blind: his file showed an id, the evidence and the narrative, with no checker verdict, rule id, template or source. Labels: `consistent`, `inconsistent`, `unsure` (note required), by the round-1 rubric, unchanged (rubric version 3 with its final clauses). **The labels are final when committed: there was no correction round**, and no second rater's view was used to change a label.
- A second rater labelled the same 26. As recorded in its file, the rater is "Claude, fresh chat" and the conditions were: saw only the sample file and this rubric. Agreement is reported below; disagreements are reported only.

## Raw consistency of the primary model (no labels needed)

Share of narratives with at least one checker violation, per kind and in total. Points inside an engine or a file are correlated; the cluster bootstrap resamples engines and files.

| Kind | Narratives | Rejected (raw violation rate) | Wilson 95% |
| --- | --- | --- | --- |
| rul | 80 | 2 (0.025) | [0.007, 0.087] |
| anomaly | 60 | 4 (0.067) | [0.026, 0.159] |
| all | 140 | 6 (0.043) | [0.020, 0.090] |

- Cluster bootstrap (seed 2026) for the overall rate: [0.014, 0.077].
- Narratives with each rule (one narrative can have several): form 0, number 0, unit 0, sign 0, name 0, statistic 2, direction 0, unlisted 0, base 0, unsupported 3, side 1, kind 0.
- Sentences the rules could not check: direction 116, statistic 1.
- Fallback share (rejected, the template would be shown): 6/140. Cut off by the length limit: 0.

## Hand labels of the primary model

### Ganesh's labels

Sample: 6 rejected and 20 accepted narratives; 0 labelled `unsure` (excluded from every rate below).

| Measure | Count | Share [Wilson 95%] |
| --- | --- | --- |
| False rejection: labelled consistent, among labelled rejected | 4/6 | 0.667 [0.300, 0.903] |
| False accept: labelled inconsistent, among labelled accepted | 3/20 | 0.150 [0.052, 0.360] |
| Catch rate: rejected, among all labelled inconsistent | 2/5 | 0.400 [0.118, 0.769] |

Labelled inconsistent in the whole sample: 5. Accepted narratives labelled consistent or inconsistent: 20.

- **H4.2:** not supported: the narrator did not misstate often enough to need the checker.
- **Narrative half of the Stage 4 exit:** FAIL: the checker accepted a narrative labelled inconsistent.

With 6 rejected and 20 accepted narratives labelled, the intervals are wide. Zero misses among 20 accepted narratives would bound the false-accept rate only to about 14% (exact one-sided) or 16.1% (two-sided Wilson).

H4.2's verdict is decided by its first condition, the raw violation rate against 5%, before any label is used; the catch rate above is reported but did not enter the verdict.

### `unsure` labels, verbatim

- none

## Second rater

Exact-label agreement with Ganesh's labels 17/26, Cohen's kappa 0.13. Disagreements are reported only; no label was changed.

| Id | Ganesh | Second rater |
| --- | --- | --- |
| n02 | consistent | inconsistent |
| n05 | inconsistent | consistent |
| n10 | consistent | inconsistent |
| n11 | consistent | unsure |
| n15 | consistent | inconsistent |
| n16 | consistent | unsure |
| n20 | consistent | inconsistent |
| n23 | inconsistent | consistent |
| n24 | inconsistent | consistent |

## Other models (context only)

Same checker, same evaluation points. Never sampled for labels, never used for H4.2, the exit or a choice.

| Model | Narratives | Rejected (rate) | Rules | Cut off |
| --- | --- | --- | --- | --- |
| B gemma3:4b-it-q4_K_M | 140 | 15 (0.107) | form 0, number 4, unit 2, sign 0, name 0, statistic 3, direction 0, unlisted 0, base 1, unsupported 7, side 0, kind 0 | 0 |
| C phi4-mini:3.8b-q4_K_M | 140 | 63 (0.450) | form 28, number 14, unit 0, sign 0, name 2, statistic 6, direction 0, unlisted 0, base 0, unsupported 27, side 2, kind 0 | 15 |

## Description only: examples

Rejected narratives of the primary model, one per rule that fired, **shown as rejected examples; they are never shown by the API**. The checker's rule ids come first.

- `anomaly/valve1/14/241` (statistic): The model's alarm score is 0.402, which is above the threshold of 0.386 by a margin of 0.016. The output depends on the motor_current sensor, which has a contribution score of 0.01 and 0.007 from its recent average and latest value respectively, both raising the score. The pressure sensor contributes 0.007, also raising the score. The temperature sensor is outside its normal range by 0.12. Among eight sensors, seven are inside their normal range. The model's base score on normal training data is 0.377.

- `anomaly/valve1/0/282` (unsupported): The model's anomaly score is 0.403, which is above the threshold of 0.386 by a margin of 0.017. The output depends on the motor_current sensor, which raises the score due to its recent trend, and on the pressure sensor, which raises the score both due to its gap from its recent average and its latest value. The model's base score on normal training data is 0.377. All eight sensors are within their normal range.

- `anomaly/valve2/2/825` (side): The model's anomaly score is 0.402, which is above the threshold of 0.386 by a margin of 0.016. The output depends on the pressure sensor's latest value, which raises the score by 0.018, the voltage sensor's latest value, which raises the score by 0.010, and the voltage sensor's gap from its recent average, which raises the score by 0.009. The overall contribution from other features is -0.011. All eight sensors are within their normal range.

The fallback template for two points (what the API shows when the model's text is rejected):

- `rul/18/128`: The model predicts about 82.7 cycles of remaining useful life, with a 90% interval from 54.3 to 140.6 cycles; the interval comes from separate models and is not explained. Compared with the model's average prediction of 103.9 cycles, the prediction depends most on the recent variability of sensor_14 (lowers it by 21.5 cycles), the recent average of sensor_4 (raises it by 9.3 cycles) and the recent average of sensor_9 (lowers it by 7.2 cycles). This shows what the prediction depends on, not what happens inside the engine.

- `anomaly/other/12/346`: The row scores 0.400, 0.014 above the alarm threshold of 0.386. Relative to the model's base score of 0.377, the score depends most on the gap of the motor_current sensor from its recent average (raises it by 0.012), the gap of the voltage sensor from its recent average (raises it by 0.011) and the recent average of the volume_flow_rate_rms sensor (raises it by 0.010). 8 of 8 sensors are inside their normal training ranges. This shows what the score depends on, not what happened to the machine.

## Limitations

- 26 labelled narratives (6 rejected, 20 accepted): intervals are wide, and the false-accept and catch rates are estimates from a sample of the primary model's 140 narratives.
- One labeller (Ganesh); labels final when committed.
- The fresh RUL cuts are on round 1's engines; the fresh alarms are in other runs of round 1's files. Round 2 is a re-test on partly the same units, not on new ones.
- The checker, the evidence and the prompt were revised after round 1's labelled narratives were seen; those narratives motivated the changes and are not a test of them. The checker was developed and its negated-cause exception widened on the development set only.
- This report does not analyse why the checker missed or wrongly rejected narratives; the labelled notes are in `data/labels/`.
- Nothing here changes the checker. A rule change after this report is a recorded change that needs a new sample. This is the last round (plan, decision 6).
- No test data was used.
