# Stage 1 synthetic injection results

**Synthetic, validation files only, not part of the headline.** These numbers describe how the three frozen detectors react to controlled, artificial anomalies. They are not comparable with the real-data F1 in the README and do not count toward the Stage 1 exit criterion.

All numbers below are copied from the output of `uv run python scripts/run_synthetic.py`, run by Ganesh on 2026-12-14. Nothing else went into this document. The script loads only training and validation files; it has no code path for the test split.

## What was done

- **Data:** the 7 validation files, each cut at its first real anomaly so that every unmarked row is clean. Used: other/8, other/10, other/12, valve1/0, valve1/9, valve1/14, valve2/2 (465 to 474 scored rows each). No file was skipped.
- **Injection** (into the protocol-C-standardized data, one sensor per injection chosen with the seed): spike, one row; shift, a permanent offset from the onset to the end of the file; drift, a linear ramp over 50 rows that returns to normal; burst, Gaussian noise over 20 rows.
- **Magnitudes** in units of sigma, where sigma is each sensor's normal std fitted by the fixed z-score (so the scale is the fixed z-score's own): spike 2, 4, 8; shift, drift and burst 1, 2, 4.
- **Repeats:** 5 injections per file per type and magnitude, each in its own copy of the file, so 35 injections per cell.
- **Detectors:** the Isolation Forest (refit from the training files; the script first checked that the refit reproduces the stored threshold), the rolling z-score (window 30) and the fixed z-score, each at its **stored real-data threshold**. Nothing was tuned for synthetic data.
- **Columns:**
    - AP: average precision of injected rows against clean rows (threshold-free).
    - recall: share of injected rows with an alarm, at the stored threshold.
    - clean alarm: share of clean rows with an alarm, at the same threshold. Read recall together with this column.
    - event hit: share of the 35 injections with at least one injected row flagged. This is event-level, not row-level.

## Results

### Spike

| magnitude | detector | AP | recall | clean alarm | event hit |
| --- | --- | --- | --- | --- | --- |
| 2 | isolation forest | 0.016 | 0.429 | 0.121 | 0.429 |
| 2 | rolling z-score (w=30) | 0.434 | 1.000 | 0.996 | 1.000 |
| 2 | fixed z-score | 0.006 | 0.886 | 0.457 | 0.886 |
| 4 | isolation forest | 0.016 | 0.657 | 0.126 | 0.657 |
| 4 | rolling z-score (w=30) | 0.628 | 1.000 | 0.997 | 1.000 |
| 4 | fixed z-score | 0.413 | 1.000 | 0.457 | 1.000 |
| 8 | isolation forest | 0.025 | 0.743 | 0.163 | 0.743 |
| 8 | rolling z-score (w=30) | 0.903 | 1.000 | 0.996 | 1.000 |
| 8 | fixed z-score | 1.000 | 1.000 | 0.457 | 1.000 |

### Shift

| magnitude | detector | AP | recall | clean alarm | event hit |
| --- | --- | --- | --- | --- | --- |
| 1 | isolation forest | 0.823 | 0.514 | 0.066 | 1.000 |
| 1 | rolling z-score (w=30) | 0.412 | 0.995 | 0.998 | 1.000 |
| 1 | fixed z-score | 0.520 | 0.612 | 0.432 | 1.000 |
| 2 | isolation forest | 0.908 | 0.646 | 0.070 | 1.000 |
| 2 | rolling z-score (w=30) | 0.503 | 0.995 | 0.998 | 1.000 |
| 2 | fixed z-score | 0.788 | 0.921 | 0.437 | 1.000 |
| 4 | isolation forest | 0.966 | 0.891 | 0.076 | 1.000 |
| 4 | rolling z-score (w=30) | 0.510 | 0.996 | 0.997 | 1.000 |
| 4 | fixed z-score | 0.991 | 0.998 | 0.430 | 1.000 |

### Drift

| magnitude | detector | AP | recall | clean alarm | event hit |
| --- | --- | --- | --- | --- | --- |
| 1 | isolation forest | 0.139 | 0.202 | 0.137 | 0.886 |
| 1 | rolling z-score (w=30) | 0.115 | 0.998 | 0.997 | 1.000 |
| 1 | fixed z-score | 0.113 | 0.497 | 0.457 | 1.000 |
| 2 | isolation forest | 0.199 | 0.382 | 0.193 | 1.000 |
| 2 | rolling z-score (w=30) | 0.123 | 1.000 | 0.997 | 1.000 |
| 2 | fixed z-score | 0.152 | 0.634 | 0.458 | 1.000 |
| 4 | isolation forest | 0.310 | 0.613 | 0.228 | 1.000 |
| 4 | rolling z-score (w=30) | 0.128 | 1.000 | 0.997 | 1.000 |
| 4 | fixed z-score | 0.482 | 0.825 | 0.453 | 1.000 |

### Noise burst

| magnitude | detector | AP | recall | clean alarm | event hit |
| --- | --- | --- | --- | --- | --- |
| 1 | isolation forest | 0.110 | 0.347 | 0.136 | 0.857 |
| 1 | rolling z-score (w=30) | 0.100 | 0.994 | 0.996 | 1.000 |
| 1 | fixed z-score | 0.053 | 0.553 | 0.458 | 1.000 |
| 2 | isolation forest | 0.126 | 0.396 | 0.154 | 1.000 |
| 2 | rolling z-score (w=30) | 0.144 | 0.997 | 0.997 | 1.000 |
| 2 | fixed z-score | 0.189 | 0.717 | 0.457 | 1.000 |
| 4 | isolation forest | 0.291 | 0.740 | 0.196 | 1.000 |
| 4 | rolling z-score (w=30) | 0.141 | 0.999 | 0.997 | 1.000 |
| 4 | fixed z-score | 0.540 | 0.881 | 0.456 | 1.000 |

## What it says about H1.3

H1.3: "On synthetic data, z-score catches spikes well and slow drifts poorly."

- **The rolling z-score's recall and event hit rate say nothing here.** Its stored threshold alarms on about 99.6 to 99.8% of clean rows, so it "hits" every injection and has recall near 1 in every cell. Only its AP separates injected from clean rows, so the readings below use AP.
- **Spikes, supported for large magnitudes.** At 8 sigma the rolling z-score has AP 0.903 and the fixed z-score 1.000. At 2 sigma the picture is mixed: rolling 0.434, fixed 0.006. The fixed z-score's event hit rate is 0.886 at 2 sigma, but with a clean alarm rate of 0.457 that is not selective.
- **Drift, supported for the rolling z-score.** Its AP is 0.115, 0.123 and 0.128 at 1, 2 and 4 sigma: low, and almost unchanged with magnitude. The fixed z-score is also low at 1 and 2 sigma (0.113, 0.152) but reaches 0.482 at 4 sigma. So "slow drifts are caught poorly" holds for the rolling variant at every magnitude, and for the fixed variant at small magnitudes. This is consistent with a rolling window following the ramp, but this run does not test that explanation.
- **A related pattern for shifts.** The rolling z-score's AP stays at 0.412 to 0.510 for a permanent shift at every magnitude, while the fixed z-score rises from 0.520 to 0.991 and the Isolation Forest from 0.823 to 0.966. This fits H1.1's idea that the rolling window absorbs a level change. It is a synthetic check of that idea, not a test of H1.1 on real files.
- **Isolation Forest, not part of H1.3.** It ranks shifts best at small magnitude (AP 0.823 at 1 sigma against 0.520 for the fixed z-score). It ranks single-row spikes poorly: AP 0.016, 0.016 and 0.025 at 2, 4 and 8 sigma, with recall 0.43 to 0.74. This run does not say why.

## Limits

- Everything is synthetic, from validation files only, and thresholds are the real-data thresholds, so recall and clean alarm depend on where those thresholds landed. The rolling z-score's collapsed threshold makes its recall and clean alarm columns uninformative.
- 35 injections per cell, one sensor per injection, chosen with a seed. Single run; no spread across seeds was measured.
- Magnitudes are in the fixed z-score's sigma, which is a convenient scale, not a neutral one.
- Window features are causal, so rows after an injected segment can still see it. Clean rows after a drift or burst may alarm for that reason (the Isolation Forest's clean alarm rate is 0.136 to 0.228 for those types, against 0.066 to 0.076 for shifts). This run does not test that.
- None of this is evidence about real SKAB faults; see [stage1-failure-analysis.md](stage1-failure-analysis.md) for the real test files.
