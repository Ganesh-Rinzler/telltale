# Stage 0 findings

Date: 2026-12-04 · Tickets: TAT-16 to TAT-18

Descriptive results from [00_skab_eda.ipynb](../notebooks/00_skab_eda.ipynb) and [01_cmapss_eda.ipynb](../notebooks/01_cmapss_eda.ipynb). No detector or model was fitted and nothing was scored. The options under [Implications](#implications) were decided in TAT-21 and TAT-22 (parent TAT-19).

## Reproduction status

| Part | Status |
| --- | --- |
| SKAB (S1–S6 and appendix) | Reproduced: Ganesh ran the notebook and verified that the numbers match (confirmed 2026-12-08) |
| FD001 (C1–C4) | Reproduced: Ganesh ran the notebook and verified that the numbers match (confirmed 2026-12-08) |

The conformal coverage table under [Implications](#implications) is calculated from theory, not produced by either notebook.

## Limitations

- **SKAB exploration saw future test files.** No SKAB split existed, so every file was explored, including files that will later be in test. The final SKAB results therefore cannot be called fully blind. These findings are for split and protocol design only; later feature and threshold choices must come from training and validation files.
- **FD001 test data was not examined.** Only the number of test engines was read, from the unit column. `RUL_FD001.txt` was not opened by the notebook.
- **FD001 exploration used all training engines,** including those that will become validation and calibration engines. Choices such as which sensors to drop should be confirmed on the fitting engines alone.

## SKAB

35 files: `valve1` 16, `other` 14, `valve2` 4, `anomaly-free` 1. The groups are folders; `other` mixes fault types.

### S1. Rows, sampling, duplicates, missing values

| Group | Files | Rows, total | Rows per file (min / median / max) | Longest gap |
| --- | --- | --- | --- | --- |
| anomaly-free | 1 | 9,405 | 9,405 | 2 s |
| valve1 | 16 | 18,160 | 1,075 / 1,144.5 / 1,154 | 76 s |
| valve2 | 4 | 4,312 | 995 / 1,094 / 1,129 | 64 s |
| other | 14 | 14,929 | 745 / 1,140.5 / 1,327 | 247 s |

- Sampling is nominally 1 s but not exactly regular: of 46,771 intervals, 44,222 are 1 s, 2,479 are 2 s and nine exceed 5 s.
- Typical experiment file: about 1,200 s long.
- No duplicated timestamps, no backward steps, no missing sensor values and no missing labels. The `anomaly-free` labels are zeros added by the loader, not measured.

### S2. Anomaly share and segments

- Each of the 34 experiment files has exactly one anomaly segment.

| Group | Anomaly share (min / median / max) | Segment length in rows (min / median / max) |
| --- | --- | --- |
| valve1 | 0.313 / 0.350 / 0.370 | 337 / 401 / 405 |
| valve2 | 0.313 / 0.350 / 0.397 | 333 / 394.5 / 395 |
| other | 0.252 / 0.350 / 0.492 | 188 / 396.5 / 586 |

- Anomalous share of all rows: 0.349 over the experiment files, 0.279 including `anomaly-free`.
- Per-file values are in the [appendix](#appendix-skab-per-file).

### S3. Normal stretch before the first anomaly

| Group | Prefix rows (min / median / max) | Prefix seconds (min / median / max) |
| --- | --- | --- |
| valve1 | 566 / 573 / 578 | 599 / 600 / 666 |
| valve2 | 560 / 563 / 565 | 600 / 600 / 600 |
| other | 104 / 570.5 / 796 | 354 / 600 / 840 |

- The shortest prefix is in `other/2` (104 rows, 354 s).

### S4. Which sensors shift

Shift = (anomalous mean − normal mean) / normal std, computed inside each file. Table: median over files, with the number of files moving down.

| Sensor | valve1 (16) | valve2 (4) | other (14) |
| --- | --- | --- | --- |
| volume_flow_rate_rms | −4.38 (16 down) | −3.85 (4 down) | −1.18 (9 down) |
| thermocouple | −0.44 (15 down) | −0.98 (4 down) | −0.09 (7 down) |
| temperature | −0.20 (9 down) | 0.04 (2 down) | −0.63 (10 down) |
| accelerometer1_rms | 0.16 (4 down) | 0.13 (1 down) | −0.20 (9 down) |
| accelerometer2_rms | 0.08 (5 down) | 0.13 (1 down) | 0.73 (5 down) |
| current | −0.03 (9 down) | −0.01 (2 down) | 0.06 (4 down) |
| pressure | 0.02 (7 down) | −0.07 (3 down) | 0.00 (6 down) |
| voltage | 0.01 (7 down) | −0.04 (3 down) | −0.03 (8 down) |

- **Valve groups:** volume flow falls in all 20 files. No other sensor has a median shift above one normal std in size.
- **`other`:** direction is mixed. Individual files reach extreme values (accelerometers up to about +115, volume flow down to −44.5).
- **Caution:** in the example plots, temperature and thermocouple drift during normal rows too, so their mean shift may partly reflect time rather than the fault.
- **Caution:** this measure sees changes in level only, not changed relationships between sensors or short transients.

### S5. Do normal levels differ between files?

Normal rows only. Ratio = std of the file means / median within-file std.

| Sensor | Lowest to highest file mean | Ratio |
| --- | --- | --- |
| accelerometer1_rms | 0.026 to 0.249 | 207 |
| accelerometer2_rms | 0.039 to 0.291 | 83 |
| volume_flow_rate_rms | 31.9 to 127.6 | 86 |
| thermocouple | 22.1 to 30.7 | 52 |
| temperature | 67.3 to 93.5 | 14 |
| current | 0.95 to 2.47 | 2.4 |
| voltage | 227.0 to 231.6 | 0.12 |
| pressure | 0.004 to 0.131 | 0.12 |

- Yes, strongly, for six of the eight sensors. Volume flow shows distinct operating levels: about 32 in `valve1` and `valve2`, about 77 in `other/1`–`4`, and about 125–128 in `anomaly-free` and most of `other/5`–`14` (`other/13` is lower, 98, with a large spread).
- Temperature and thermocouple also change gradually from file to file within `valve1`.
- `anomaly-free` does not represent normal operation in the valve files.

### S6. Changepoint versus anomaly

- Changepoints per experiment file: four in 29 files, three in 3, two in 2 (129 in total).
- All 66 anomaly switches (start of a segment, or first normal row after it) have a changepoint exactly on them. A segment that lasts to the end of its file has no end switch.
- The other 63 changepoints lie inside the anomaly segment; 49 of them are 55–60 rows from a switch.
- So `changepoint` is not a copy of the switches in `anomaly`. The data does not say what the inner ones mark.

## C-MAPSS FD001 (training data)

### C1. Engines, rows, lifetimes

- 100 training engines, 20,631 rows. Test set: 100 engines (count only).
- Cycles to failure: min 128, lower quartile 177, median 199, mean 206.3, upper quartile 229.25, max 362, std 46.3. The longest lives form a thin right tail.

### C2. Constant and near-constant columns

- **Constant:** `setting_3` and sensors 1, 5, 10, 16, 18, 19.
- **Near-constant:** `sensor_6` has two values, one of them in 98.0% of rows.
- **Few levels:** `setting_2` and `sensor_17` have 13 distinct values each. `sensor_17` still trends (C3); `setting_2` does not.

### C3. Trends against cycles to failure

Rank correlation with `rul` inside each engine; `median |r|` over engines.

| Behaviour toward failure | Sensors (median abs r) |
| --- | --- |
| Rises in all 100 engines | 11 (0.82), 4 (0.78), 8 (0.77), 13 (0.76), 15 (0.72), 2 (0.67), 17 (0.66), 3 (0.64) |
| Falls in all 100 engines | 12 (0.81), 7 (0.77), 21 (0.71), 20 (0.71) |
| Strong, but direction differs between engines | 14 (0.77; rises in 60, falls in 40), 9 (0.75; rises in 71, falls in 29) |
| Weak | 6 (0.13; defined in only 62 engines, because it is constant in the rest) |
| No trend | `setting_1`, `setting_2` (0.04 each) |

- In the sample plots the trending sensors change slowly early in life and faster near failure.

### C4. Correlated columns

Groups link columns with `|r|` at or above the level; a group can be a chain.

| Level | Pooled rows | Median over engines |
| --- | --- | --- |
| 0.8 | {4, 7, 11, 12} (weakest pair 0.79); {8, 13} (0.83); {9, 14} (0.96) | none |
| 0.9 | {9, 14} (0.96) | none |

- Median over engines, the strongest pairs are just below 0.8: 11–12 (−0.80 rounded), 4–11 (0.78), 4–12 (−0.78). The grouping is therefore sensitive to the level chosen.
- Sensors 9 and 14 are tightly linked pooled (0.96) and less so inside a typical engine (0.74).
- Most trending sensors are at least moderately correlated with each other. This does not separate a physical link from shared degradation over time.
- Settings 1 and 2 show almost no correlation with the sensors.

## Implications

Decided in TAT-21 and TAT-22 (parent TAT-19): SKAB protocol C, FD001 60/20/20 by lifetime. See docs/decisions.md and data/splits/.

### SKAB protocol (TAT-21/TAT-22)

**Option A: split by file; learn normal from the normal rows of training files.**

| Pros | Cons |
| --- | --- |
| Nothing is fitted on a test file, matching the project rules as written | Normal levels differ widely between files (S5), so a test file's normal may look anomalous if its operating level is rare or absent in training |
| Much more normal data to learn from, including `anomaly-free` | The split probably needs to spread groups and operating levels across train, validation and test; `other/1`–`4` form a level with only four files |
| Every row of a test file can be scored, from the first | Choosing the split by operating level uses sensor values of files that become test; splitting by folder and file name alone avoids that but may leave a level uncovered |
| One fitted pipeline, simple to explain and to reuse in the API | Gradual file-to-file change in temperature and thermocouple can put held-out files outside the training range |

**Option B: fit on each file's normal prefix.**

| Pros | Cons |
| --- | --- |
| Adapts to each file's operating level, so differences in S5 matter much less | Statistics come from the test file itself. This needs an explicit decision that a leading stretch is allowed setup data, as an exception to "fit on training data only" |
| Most files offer about 600 s of normal data before the anomaly | The prefix length must be fixed in advance from training and validation files, never read from the label. The shortest prefix seen is 104 rows (`other/2`), so a longer fixed length would include anomalous rows in at least that file |
| Resembles commissioning a detector on a machine known to be healthy | A short, autocorrelated sample gives unstable estimates, and drift within a file (S4) moves later normal rows away from it |
| Needs no cross-file transfer | Prefix rows cannot be scored, which changes the evaluated rows and the anomaly share; it assumes every recording starts healthy |

Under either option, uneven sampling (S1) means a window counted in rows does not cover a fixed time span.

### FD001 validation and calibration engines (TAT-21/TAT-22)

100 training engines are divided into fitting, validation and calibration. Split conformal uses one prediction per calibration engine. The coverage figures below are theory for a 90% target (still to be confirmed), assuming calibration and test points are exchangeable; they are not results from this data.

| Calibration engines | Expected coverage | Std of coverage across calibration draws | Note |
| --- | --- | --- | --- |
| 10 | 0.909 | about 0.083 | The interval half-width is the single largest calibration error; 9 is the minimum for a finite 90% interval |
| 15 | 0.938 | about 0.059 | Rounding makes it conservative: again the largest error |
| 20 | 0.905 | about 0.063 | Second-largest error |
| 30 | 0.903 | about 0.052 | Third-largest error |

| Option (fit / validation / calibration) | Pros | Cons |
| --- | --- | --- |
| 80 / 10 / 10 | Most engines for fitting | Noisy model selection and RUL cap choice; coverage can land far from the target; one unusual engine sets the width |
| 70 / 15 / 15 | Middle ground | Still noisy; 15 gives conservative, likely wider intervals |
| 60 / 20 / 20 | Steadier selection and calibration | A quarter fewer fitting engines than 80 / 10 / 10 |
| 60 / 15 / 25 or 50 / 20 / 30 | Favours calibration, the harder thing to estimate from few points | Fewer fitting or validation engines |
| Cross-validation over 80 for fitting and selection, 20 held for calibration | Selection uses many engines and is less noisy; final model fits on 80 | More compute; folds must also be frozen by engine; departs from a single fixed validation set |

Points that apply to every option:

- Lifetimes range from 128 to 362 cycles (C1), so a small random subset can be unrepresentative. Stratifying by lifetime is possible, using training engines only.
- Calibration engines run to failure while test recordings stop early. Calibration predictions need a cut point per engine, chosen without looking at the test trajectories (a stage 3 design point).
- Calibration engines must not be used for fitting, early stopping or the RUL cap.

## Appendix: SKAB per file

| File | Rows | Anomaly share | Segment rows | Prefix rows | Prefix seconds |
| --- | --- | --- | --- | --- | --- |
| anomaly-free/anomaly-free | 9,405 | 0.000 | none | n/a | n/a |
| other/1 | 745 | 0.252 | 188 | 557 | 584 |
| other/2 | 780 | 0.492 | 384 | 104 | 354 |
| other/3 | 1,137 | 0.350 | 398 | 568 | 599 |
| other/4 | 1,191 | 0.332 | 395 | 796 | 840 |
| other/5 | 1,155 | 0.355 | 410 | 572 | 600 |
| other/6 | 1,147 | 0.350 | 402 | 573 | 600 |
| other/7 | 1,090 | 0.318 | 347 | 572 | 600 |
| other/8 | 1,147 | 0.351 | 403 | 572 | 601 |
| other/9 | 1,144 | 0.351 | 401 | 572 | 599 |
| other/10 | 1,327 | 0.442 | 586 | 570 | 600 |
| other/11 | 1,190 | 0.379 | 451 | 570 | 600 |
| other/12 | 1,048 | 0.295 | 309 | 568 | 600 |
| other/13 | 923 | 0.287 | 265 | 495 | 597 |
| other/14 | 905 | 0.334 | 302 | 571 | 600 |
| valve1/0 | 1,147 | 0.350 | 401 | 573 | 600 |
| valve1/1 | 1,145 | 0.351 | 402 | 572 | 600 |
| valve1/2 | 1,075 | 0.313 | 337 | 566 | 666 |
| valve1/3 | 1,148 | 0.352 | 404 | 573 | 600 |
| valve1/4 | 1,095 | 0.319 | 349 | 573 | 600 |
| valve1/5 | 1,154 | 0.349 | 403 | 577 | 600 |
| valve1/6 | 1,154 | 0.351 | 405 | 576 | 600 |
| valve1/7 | 1,094 | 0.370 | 405 | 578 | 600 |
| valve1/8 | 1,144 | 0.350 | 400 | 572 | 599 |
| valve1/9 | 1,148 | 0.350 | 402 | 574 | 600 |
| valve1/10 | 1,146 | 0.350 | 401 | 573 | 600 |
| valve1/11 | 1,141 | 0.350 | 399 | 572 | 600 |
| valve1/12 | 1,140 | 0.350 | 399 | 570 | 600 |
| valve1/13 | 1,140 | 0.350 | 399 | 570 | 600 |
| valve1/14 | 1,139 | 0.350 | 399 | 569 | 600 |
| valve1/15 | 1,150 | 0.351 | 404 | 574 | 600 |
| valve2/0 | 1,125 | 0.350 | 394 | 562 | 600 |
| valve2/1 | 1,063 | 0.313 | 333 | 560 | 600 |
| valve2/2 | 1,129 | 0.350 | 395 | 565 | 600 |
| valve2/3 | 995 | 0.397 | 395 | 564 | 600 |
