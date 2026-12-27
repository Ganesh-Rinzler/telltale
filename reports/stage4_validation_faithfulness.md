# Stage 4 faithfulness of the explanations (validation only)

- **validation only; not a held-out result.** The FD001 and SKAB test sets are not loaded.
- date: 2026-12-27; git commit: bffa0b483f49c5f5f740f50ae5ff5c60c04e3fc8; git_dirty: false
- scikit-learn 1.10.0; shap 0.54.1; points: 100 RUL cuts, 175 SKAB alarms
- rul_gbm.json SHA-256: `25c3a7798a40243e9a8f29d60f28704de0d780a10dd78289024a4066e6a82c05`
- iforest.json SHA-256: `5a25d63dc842d07c432ae308d3ed58908736f3cfc7d9ea6551c61e6732c83373`
- FD001 manifest SHA-256: `7aa5c8822417205ede1dea13e175bac8df8dfd350f3fa7e4103163317b6d52ab`
- FD001 validation cuts SHA-256: `52f0394163a2c68ba006d9d2518b5d6a3cea220b8db382c28aba98b508f87db5`
- SKAB manifest SHA-256: `03b23c04b4bdc05dddcd4823a3818203bf58de98580f978e2509756aad6cb96f`
- nothing was chosen or changed in this run; every number below is computed in this run

## The rule (fixed before the run)

- Data: validation only. Test sets are not loaded. Validation data chose the point model, the forest settings and the threshold, so this measures how the models behave, not how they generalise.
- Output explained: RUL, the point model's raw prediction (capped target, unclipped), contributions in cycles; anomaly, our score (higher = more anomalous), contributions in score units (a proportional rescaling of path-length SHAP values, not exact SHAP on the score). tree_path_dependent TreeSHAP for both.
- Replacement value: the training median of each model input column (RUL: window features at k 50 of every cycle of the 60 fit engines; anomaly: window features of the equal-weight normal fit rows of the 21 training files). Unit of replacement: one model input column.
- delta(S) = f(x) - f(x with the columns of S replaced by their medians). T = the top 3 columns by absolute contribution (ties by column order). D_1..D_100 = random sets of 3 columns drawn uniformly without replacement from all columns, one numpy generator, seed 2026, points in order, draws in order.
- ratio = median over points of |delta(T)| / mean_j |delta(D_j)|. If the denominator is 0 and the numerator is above 0 the point's ratio is +infinity; if both are 0 the point is left out of the ratio and counted.
- win share = fraction of points where |delta(T)| is strictly greater than the median over j of |delta(D_j)|.
- direction agreement = fraction of points where sign(delta(T)) equals the sign of the summed top-3 contributions; delta(T) = 0 or a zero sum counts as not agreeing.
- H4.1 (RUL) passes if ratio >= 3.0 and win share >= 0.75. Stage 4 exit, faithfulness half: H4.1 and direction agreement >= 0.75. The anomaly model uses the same numbers and is labelled anomaly faithfulness, not H4.1. Computed unrounded.
- Reported only, in no pass condition: the bottom-3 columns as a control; k = 1 and 5; a 2000-resample bootstrap over engines (RUL) or files (anomaly), seed 2026; sensor-level replacement (all columns of a sensor together, top-3 sensors by summed absolute contribution against 3 random sensors).
- Anomaly points: the scored rows with score >= the config threshold in each validation file; a file with more than 25 alarms contributes 25 drawn without replacement (seed 2026, files in sorted order). Selected before any SHAP value was computed.

## RUL (H4.1)

- points: 100; effects in cycles
- **ratio 4.7491** (needs >= 3.0); **win share 0.9700** (needs >= 0.75); **direction agreement 0.9500** (needs >= 0.75)
- ratio and win share condition (H4.1): **PASS**; with direction agreement (faithfulness half of the Stage 4 exit): **PASS**
- bootstrap 95% intervals (reported only): ratio (4.3236, 5.9466), win share (0.9400, 1.0000), direction (0.9100, 0.9800)
- control, bottom-3 columns: ratio 0.0000, win share 0.0100

| Units | k | Points | Mean abs effect, top | Mean abs effect, random | Ratio (median) | Win share | Direction | Ratio left out / infinite / direction zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| columns (primary) | 3 | 100 | 17.5421 | 3.4170 | 4.7491 | 0.9700 | 0.9500 | 0 / 0 / 0 |
| columns, k=1 (descriptive) | 1 | 100 | 10.2682 | 1.4164 | 5.0996 | 0.9800 | 0.9700 | 0 / 0 / 2 |
| columns, k=5 (descriptive) | 5 | 100 | 20.2976 | 5.1015 | 4.1994 | 0.9200 | 0.9000 | 0 / 0 / 0 |
| sensors (secondary, not in the rule) | 3 | 100 | 21.5935 | 10.3419 | 1.9839 | 0.8400 | 0.9000 | 0 / 0 / 0 |

## Anomaly faithfulness

- points: 175; effects in score units
- **ratio 6.9838** (needs >= 3.0); **win share 1.0000** (needs >= 0.75); **direction agreement 1.0000** (needs >= 0.75)
- ratio and win share condition (anomaly faithfulness): **PASS**; with direction agreement (faithfulness half of the Stage 4 exit): **PASS**
- bootstrap 95% intervals (reported only): ratio (5.9577, 7.6874), win share (1.0000, 1.0000), direction (1.0000, 1.0000)
- control, bottom-3 columns: ratio 0.4303, win share 0.3086

| Units | k | Points | Mean abs effect, top | Mean abs effect, random | Ratio (median) | Win share | Direction | Ratio left out / infinite / direction zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| columns (primary) | 3 | 175 | 0.0513 | 0.0074 | 6.9838 | 1.0000 | 1.0000 | 0 / 0 / 0 |
| columns, k=1 (descriptive) | 1 | 175 | 0.0236 | 0.0027 | 8.4860 | 1.0000 | 1.0000 | 0 / 0 / 0 |
| columns, k=5 (descriptive) | 5 | 175 | 0.0669 | 0.0122 | 5.4573 | 1.0000 | 1.0000 | 0 / 0 / 0 |
| sensors (secondary, not in the rule) | 3 | 175 | 0.0794 | 0.0370 | 2.0964 | 1.0000 | 1.0000 | 0 / 0 / 0 |

### Points selected (before any SHAP value was computed)

| File | Alarms | Explained | True anomalies among explained |
| --- | ---: | ---: | ---: |
| other/10 | 810 | 25 | 16 |
| other/12 | 434 | 25 | 16 |
| other/8 | 517 | 25 | 12 |
| valve1/0 | 555 | 25 | 15 |
| valve1/14 | 446 | 25 | 20 |
| valve1/9 | 442 | 25 | 22 |
| valve2/2 | 290 | 25 | 12 |

Positions of the explained rows within each file's scored rows:

- other/10: [262, 425, 455, 528, 535, 537, 623, 635, 677, 683, 688, 765, 904, 910, 924, 962, 976, 988, 1030, 1061, 1069, 1088, 1124, 1145, 1189]
- other/12: [564, 576, 584, 621, 632, 644, 646, 677, 679, 694, 695, 721, 740, 743, 755, 773, 835, 840, 866, 891, 902, 903, 905, 927, 935]
- other/8: [52, 152, 157, 594, 600, 627, 630, 643, 659, 671, 692, 695, 807, 833, 871, 902, 919, 934, 937, 938, 960, 979, 1007, 1009, 1034]
- valve1/0: [287, 352, 430, 508, 538, 542, 546, 547, 577, 636, 644, 650, 652, 689, 758, 823, 826, 859, 963, 965, 995, 1000, 1002, 1005, 1024]
- valve1/14: [143, 238, 532, 538, 573, 599, 617, 620, 634, 649, 677, 729, 735, 740, 741, 753, 787, 800, 808, 814, 825, 856, 897, 899, 949]
- valve1/9: [478, 514, 533, 565, 579, 593, 607, 616, 617, 628, 632, 677, 687, 689, 715, 725, 767, 789, 812, 813, 837, 848, 878, 889, 902]
- valve2/2: [254, 265, 281, 352, 357, 369, 389, 394, 436, 454, 455, 533, 547, 593, 642, 645, 659, 679, 681, 687, 700, 723, 789, 875, 1017]

### Top-3 SHAP sensors against the deviation view (descriptive, in no pass condition)

- mean number of sensors in both top-3 lists: 0.520; share of points with at least one in both: 0.4743; points with no sensor outside its normal range (0.5th to 99.5th percentile): 86 of 175

## Limitations

- Replacing one window feature and leaving the others untouched (for example `last` but not `mean` of one sensor) gives an input no real window could produce, so the models are queried off the data they were fitted on.
- Faithfulness shows that the model's output depends on the features SHAP ranks; it does not show that the model is right, nor that those features are causes in the engine or the machine.
- The explanations are of the RUL point model and of the Isolation Forest score; the CQR interval is not explained.
- Points inside an engine or file are correlated; the bootstrap resamples whole engines or files, and with 20 engines and 7 files the intervals are wide.
- This is validation data that chose the models. Nothing here is a held-out result.
