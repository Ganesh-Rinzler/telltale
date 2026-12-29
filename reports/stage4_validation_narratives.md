# Stage 4: narrative consistency, validation data

Numbers below are computed from `llm_cache/eval/narratives.jsonl`, the frozen checker and Ganesh's label files. They count as reproduced only after Ganesh reruns `scripts/eval_narratives.py` and gets the same numbers.

Validation files only; no test file was read or scored. Hand labels are Ganesh's.

## What was evaluated

- Evaluation set: 80 FD001 validation cuts (16 engines) and 60 SKAB validation alarms (6 files, 10 each), none of them in the 45 development points on which the prompt and the model were chosen.
- Primary model: gemma3:4b-it-q4_K_M (letter B), prompt v4 (system-text sha256 `8f8badd1a84a...`), weights digest `68ceab7e468a...`, temperature 0, seed 2026, one draw per point. Chosen on the development set by the pass rate of the frozen checker (plan version 9).
- Checker: `src/telltale/narrative/checker.py`, frozen, sha256 `9dccb482c24f...`.
- The blind sample, the H4.2 metrics and the exit use the primary model only. The other two models are context and were never used for a choice.

## How the labels were produced

- Ganesh labelled 40 narratives of the primary model (20 drawn uniformly from the 23 rejected, 20 from the accepted, seed 2026), blind: his file showed an id, the evidence and the narrative, with no checker verdict, rule id, template or source. Labels: `consistent`, `inconsistent`, `unsure` (note required), by the final rubric (plan version 12). These are the **original labels** (commit `fcc1a55`).
- A second rater labelled the same 40 after `fcc1a55`. As recorded in its file, the rater is "Claude (claude.ai chat), second rater" and the conditions were: Rated after Ganesh's labels were committed (fcc1a55). Saw the sample file and Ganesh's labels file together, so NOT blind to the primary labels; saw no checker verdicts, rule ids or key file. It is **not** independent of the original labels.
- After reviewing the disagreements Ganesh corrected 8 labels as slips (table below). The original file is unchanged. **Primary results use the corrected labels; the original labels are reported as secondary.** This choice was fixed before any metric was computed from either set.
- All 8 corrections adopt the second rater's label (8 of 8), so the corrected labels agree with it by construction; that is not a measure of reliability. Agreement is reported on the original labels only.

| Id | Original -> corrected | Reason |
| --- | --- | --- |
| n05 | inconsistent -> consistent | Misread: the narrative says 'lowers by 6.9', a positive amount. |
| n19 | inconsistent -> consistent | 'Average prediction 103.9' is correct; the base value is the model's average prediction. |
| n21 | consistent -> unsure | Near-identical narratives made to carry the same label. |
| n29 | inconsistent -> unsure | Near-identical narratives made to carry the same label. |
| n30 | inconsistent -> unsure | Near-identical narratives made to carry the same label. |
| n33 | consistent -> inconsistent | It says 'recent average'; the feature is the gap from the recent average. |
| n37 | inconsistent -> consistent | Same as n19. |
| n39 | consistent -> inconsistent | 'Recent average prediction': the same error as n01, n06 and n23. |

## Raw consistency of the primary model (no labels needed)

Share of narratives with at least one checker violation, per kind and in total. Points inside an engine or a file are correlated; the cluster bootstrap resamples engines and files.

| Kind | Narratives | Rejected (raw violation rate) | Wilson 95% |
| --- | --- | --- | --- |
| rul | 80 | 3 (0.037) | [0.013, 0.105] |
| anomaly | 60 | 20 (0.333) | [0.227, 0.459] |
| all | 140 | 23 (0.164) | [0.112, 0.234] |

- Cluster bootstrap (seed 2026) for the overall rate: [0.069, 0.253].
- Narratives with each rule (one narrative can have several): form 0, number 1, unit 0, sign 0, name 10, statistic 6, direction 0, unsupported 10, side 0, kind 0.
- Sentences the rules could not check: direction 114, statistic 10.
- Fallback share (rejected, the template would be shown): 23/140. Cut off by the length limit: 0.

## Hand labels of the primary model

### Primary: corrected labels

Sample: 20 rejected and 20 accepted narratives; 3 labelled `unsure` (excluded from every rate below).

| Measure | Count | Share [Wilson 95%] |
| --- | --- | --- |
| False rejection: labelled consistent, among labelled rejected | 4/17 | 0.235 [0.096, 0.473] |
| False accept: labelled inconsistent, among labelled accepted | 9/20 | 0.450 [0.258, 0.658] |
| Catch rate: rejected, among all labelled inconsistent | 13/22 | 0.591 [0.387, 0.767] |

Labelled inconsistent in the whole sample: 22. Accepted narratives labelled consistent or inconsistent: 20.

- **H4.2:** not supported: the checker caught fewer than 90% of the inconsistent narratives.
- **Narrative half of the Stage 4 exit:** FAIL: the checker accepted a narrative labelled inconsistent.

### Secondary: original labels (`fcc1a55`)

Sample: 20 rejected and 20 accepted narratives; 0 labelled `unsure` (excluded from every rate below).

| Measure | Count | Share [Wilson 95%] |
| --- | --- | --- |
| False rejection: labelled consistent, among labelled rejected | 6/20 | 0.300 [0.145, 0.519] |
| False accept: labelled inconsistent, among labelled accepted | 11/20 | 0.550 [0.342, 0.742] |
| Catch rate: rejected, among all labelled inconsistent | 14/25 | 0.560 [0.371, 0.733] |

Labelled inconsistent in the whole sample: 25. Accepted narratives labelled consistent or inconsistent: 20.

- **H4.2:** not supported: the checker caught fewer than 90% of the inconsistent narratives.
- **Narrative half of the Stage 4 exit:** FAIL: the checker accepted a narrative labelled inconsistent.

With 20 narratives per arm the intervals are wide. Zero misses among 20 accepted narratives would bound the false-accept rate only to about 14% (exact one-sided) or 16.1% (two-sided Wilson).

### `unsure` labels (corrected set), verbatim

- n21: ambiguous 'current sensor' naming volume_flow_rate_rms; importances described as contributing
- n29: ambiguous 'current sensor' naming volume_flow_rate_rms; importances described as contributing
- n30: ambiguous 'current sensor' naming volume_flow_rate_rms; importances described as contributing

## Second rater (original labels)

Exact-label agreement 29/40, Cohen's kappa 0.49. The second rater saw the original labels, so this overstates independent agreement.

| Id | Original | Second rater |
| --- | --- | --- |
| n03 | inconsistent | consistent |
| n05 | inconsistent | consistent |
| n11 | inconsistent | consistent |
| n19 | inconsistent | consistent |
| n21 | consistent | unsure |
| n27 | inconsistent | unsure |
| n29 | inconsistent | unsure |
| n30 | inconsistent | unsure |
| n33 | consistent | inconsistent |
| n37 | inconsistent | consistent |
| n39 | consistent | inconsistent |

## Other models (context only)

Same checker, same evaluation points. Never sampled for labels, never used for H4.2, the exit or a choice.

| Model | Narratives | Rejected (rate) | Rules | Cut off |
| --- | --- | --- | --- | --- |
| A qwen3:4b-instruct-2507-q4_K_M | 140 | 71 (0.507) | form 22, number 0, unit 0, sign 0, name 0, statistic 5, direction 0, unsupported 53, side 0, kind 3 | 10 |
| C phi4-mini:3.8b-q4_K_M | 140 | 30 (0.214) | form 7, number 8, unit 0, sign 0, name 0, statistic 4, direction 1, unsupported 11, side 3, kind 0 | 5 |

## Description only: examples

Rejected narratives of the primary model, one per rule that fired, **shown as rejected examples; they are never shown by the API**. The checker's rule ids come first.

- `rul/22/38` (number): The model predicts remaining life in cycles to be 136.2, with an interval of 88.9 to 164.3 at 90 level percent. The recent average prediction is 103.9 cycles, and sensor 4 lowers the output by -25.1 cycles, while sensor 11 and sensor 12 raise the output by 11.6 and 9.7 cycles, respectively. Thirty-eight cycles have been observed.

- `anomaly/other/12/576` (name, unsupported): The model’s output has an anomaly score of 0.497, which is above the threshold of 0.386. The current sensor, volume_flow_rate_rms, raises the output due to recent variability, gap from its recent average, and latest value. The pressure sensor and accelerometer1_rms also contribute to the output.

- `anomaly/other/8/627` (statistic): The model’s output has an anomaly score of 0.393, which is above the threshold of 0.386. Recent average voltage raises the output by 0.007, and recent variability of the thermocouple raises the output by 0.007. Recent variability of the voltage raises the output by 0.004.

- `anomaly/other/12/632` (name, unsupported): The model’s output has an anomaly score of 0.485, which is above the threshold of 0.386. The current sensor, volume_flow_rate_rms, raises the output due to recent variability, gap from its recent average, and latest value. The pressure sensor and accelerometer1_rms also contribute to the output.

The fallback template for two points (what the API shows when the model's text is rejected):

- `rul/18/107`: The model predicts about 84.1 cycles of remaining useful life, with a 90% interval from 64.7 to 144.5 cycles; the interval comes from separate models and is not explained. Compared with the model's average prediction of 103.9 cycles, the prediction depends most on the recent average of sensor_9 (lowers it by 8.9 cycles), the recent average of sensor_4 (raises it by 8.2 cycles) and the recent variability of sensor_9 (lowers it by 4.1 cycles). This shows what the prediction depends on, not what happens inside the engine.

- `anomaly/other/12/564`: The row scores 0.486, 0.100 above the alarm threshold of 0.386. Relative to the model's base score of 0.377, the score depends most on the recent variability of the volume_flow_rate_rms sensor (raises it by 0.051), the gap of the volume_flow_rate_rms sensor from its recent average (raises it by 0.023) and the latest value of the volume_flow_rate_rms sensor (raises it by 0.020). Against the normal training ranges, the volume_flow_rate_rms sensor is 12.17 range widths below its range. 7 of 8 sensors are inside theirs. This shows what the score depends on, not what happened to the machine.

## Limitations

- 40 labelled narratives, 20 per arm: intervals are wide, and the false-accept and catch rates are estimates from a sample of the primary model's 140 narratives.
- One labeller (Ganesh); labels corrected once after a second rater's disagreements; the second rater was not blind to the original labels.
- This report does not analyse why the checker missed or wrongly rejected narratives; the labelled notes are in `data/labels/`.
- Development points chose the model and the prompt; evaluation points were generated only after both were frozen. Points of one engine or file are correlated.
- Nothing here changes the checker. A rule change after this report is a recorded change that needs a new sample.
- No test data was used.
