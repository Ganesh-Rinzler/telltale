# Stage 1 failure analysis

Where the Isolation Forest fails on the 7 SKAB test files. The numbers in the first section come from the saved report, [reports/stage1_test_results.md](../reports/stage1_test_results.md). The numbers in the second section are **post hoc**: they come from `scripts/posthoc_failure_analysis.py` (TAT-41), read after the one-time test run, and were **reproduced by Ganesh on 2026-12-14** by rerunning that script (the per-file counts, shifts and false-alarm positions below match its output). Nothing was changed, tuned or re-run because of this analysis.

## From the saved report

Pooled plain F1 on test is 0.695. On validation the same detector had 0.734 (reproduced by Ganesh on 2026-12-14 by rerunning `scripts/select_iforest.py`, which also confirmed that the chosen settings match `configs/iforest.json`).

Per file, plain F1 of Isolation Forest against flag-every-row:

| File | Isolation Forest plain F1 | Flag-every-row F1 | Point-adjusted F1 | AP |
| --- | --- | --- | --- | --- |
| valve1/15 | 0.842 | 0.556 | 0.842 | 0.908 |
| other/9 | 0.814 | 0.555 | 0.817 | 0.809 |
| valve1/10 | 0.793 | 0.554 | 0.898 | 0.882 |
| valve1/5 | 0.691 | 0.553 | 0.794 | 0.680 |
| valve2/1 | 0.623 | 0.514 | 0.794 | 0.495 |
| other/13 | 0.576 | 0.487 | 0.696 | 0.579 |
| other/3 | 0.388 | 0.555 | 0.864 | 0.507 |

- It beats flag-every-row on 6 of 7 files. `other/3` is the only file below it.
- `other/3` has point-adjusted F1 of 0.864 against a plain 0.388: it alarms inside the segment, but on too few of its rows.
- `other/13` and `valve2/1` only just beat flag-every-row.
- Pooled, there are more false alarms than misses: 1,162 false positives against 600 false negatives. The alarm rate is 0.4513 while the anomaly share is 0.371.

## Post hoc: where it misses and where it alarms wrongly (reproduced)

Every test file has exactly one anomaly segment, starting at scored row 395–477.

| File | Anomalous rows | Missed (FN) | Recall | False alarms (FP) | Largest shift in the segment, in normal-row std |
| --- | --- | --- | --- | --- | --- |
| other/3 | 398 | 272 | 0.32 | 125 | volume flow -3.3 |
| other/9 | 401 | 2 | 1.00 | 180 | accelerometers +92 and +82 |
| other/13 | 265 | 64 | 0.76 | 232 | thermocouple -1.0 |
| valve1/5 | 403 | 80 | 0.80 | 209 | volume flow -4.1 |
| valve1/10 | 401 | 78 | 0.81 | 91 | volume flow -4.4, temperature -3.2 |
| valve1/15 | 404 | 0 | 1.00 | 152 | volume flow -14.8 |
| valve2/1 | 333 | 104 | 0.69 | 173 | volume flow -4.7 |

**Misses follow the size of the shift.**
- `valve1/15`, with a flow shift of about -15 std, is caught completely.
- The valve files with shifts of about -4 std are caught about 70–80% of the time.
- `other/3` has a volume-flow shift of -3.3 std and nothing else. Its median anomalous score (0.380) is barely above its median normal score (0.367), and the threshold is 0.386, so the two score distributions overlap. This is the worst file.
- `other/13` has only a -1.0 std thermocouple shift; Stage 0 recorded this file's flow level as unusual (98, with a large spread). Its recall is still 0.76, probably because its normal rows score close to the threshold (median 0.382 against 0.386), so many rows alarm, normal or not; this was not tested. This is the file with the most false alarms (232), not a file the detector separates well.
- `other/9` is caught almost completely (2 of 401 rows missed) because two accelerometers move by about 80–90 std. Stage 0 recorded that `other` mixes fault types, so files in this folder differ more than the valve files do.

**False alarms outnumber misses and cluster around the segment.**
- 720 false alarms fall before the segment and 442 after it.
- After the segment: 357 of the 442 are within 100 rows of its end. The forest's window is 100 rows long, so right after the fault the window still holds anomalous rows. This fits a lagging causal window; it was not tested.
- Before the segment: 477 of the 720 are more than 100 rows before onset, inside the normal stretch. I have no explanation. Stage 0 notes that temperature and thermocouple drift during normal rows, which is a candidate and untested.

## Against the hypotheses

- **H1.1** (the rolling z-score finds onsets, then loses them): not tested by this run. The rolling z-score alarms on 99.7% of rows, so it never became selective.
- **H1.2** (Isolation Forest wins on plain F1 because it sees changed relationships between sensors): the first half holds, 0.695 against 0.541 and 0.594. The second half is not shown. The fixed z-score also beats the rolling one, so level information alone helps, and no run separates sensor relationships from level.
- **H1.3** (synthetic data): not part of the test run.

## Limits

- Seven files with one segment each; per-file differences can come from the file as much as from the fault type. Fault types are known only by folder (`valve1`, `valve2`, `other`).
- The post hoc section comes from one detector at its frozen threshold. It describes failures; it does not test why they happen.
