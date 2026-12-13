# Stage 1 test results

- split scored: **test**
- date: 2026-12-13; git commit: 79894d77569f57cd467166711ac557119bdbc04d
- scikit-learn 1.10.0; manifest sha256 03b23c04b4bdc05dddcd4823a3818203bf58de98580f978e2509756aad6cb96f
- files (7): other/3, other/9, other/13, valve1/5, valve1/10, valve1/15, valve2/1
- scored rows: 7017; anomalous: 2605
- thresholds from the configs: rolling z-score 0.726741; fixed z-score 1.330418; isolation forest 0.386108
- nothing was chosen or changed in this run; plain F1 first, point-adjusted beside it.

## Exit criterion

**EXIT CRITERION: PASS (Isolation Forest pooled plain F1 minus rolling z-score +0.1536; minus flag-every-row +0.1533; strictly greater than both needed)**

## Headline: pooled over the scored files

| detector | plain P | plain R | plain F1 | adj P | adj R | adj F1 | AP | alarm rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rolling z-score | 0.371 | 0.997 | 0.541 | 0.372 | 1.000 | 0.542 | 0.385 | 0.9971 |
| fixed z-score | 0.475 | 0.795 | 0.594 | 0.532 | 1.000 | 0.695 | 0.667 | 0.6213 |
| isolation forest | 0.633 | 0.770 | 0.695 | 0.692 | 1.000 | 0.818 | 0.719 | 0.4513 |
| flag-every-row | 0.371 | 1.000 | 0.541 | 0.371 | 1.000 | 0.541 | 0.371 | 1.0000 |

AP of flag-every-row is the AP of a constant score: the anomaly share of the scored rows.

F1 minus flag-every-row F1 (plain, pooled): rolling z-score -0.0003; fixed z-score +0.0529; isolation forest +0.1533

## Pooled counts

| detector | TP | FP | FN | TN |
| --- | --- | --- | --- | --- |
| rolling z-score | 2598 | 4399 | 7 | 13 |
| fixed z-score | 2070 | 2290 | 535 | 2122 |
| isolation forest | 2005 | 1162 | 600 | 3250 |
| flag-every-row | 2605 | 4412 | 0 | 0 |

## Per file (diagnostic)

| file | flag-all F1 | rolling z-score plain F1 | rolling z-score adj F1 | rolling z-score AP | fixed z-score plain F1 | fixed z-score adj F1 | fixed z-score AP | isolation forest plain F1 | isolation forest adj F1 | isolation forest AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| other/3 | 0.555 | 0.553 | 0.555 | 0.372 | 0.480 | 0.817 | 0.436 | 0.388 | 0.864 | 0.507 |
| other/9 | 0.555 | 0.553 | 0.555 | 0.439 | 0.752 | 0.752 | 0.998 | 0.814 | 0.817 | 0.809 |
| other/13 | 0.487 | 0.488 | 0.488 | 0.332 | 0.404 | 0.661 | 0.326 | 0.576 | 0.696 | 0.579 |
| valve1/5 | 0.553 | 0.554 | 0.554 | 0.371 | 0.664 | 0.725 | 0.497 | 0.691 | 0.794 | 0.680 |
| valve1/10 | 0.554 | 0.554 | 0.555 | 0.380 | 0.569 | 0.623 | 0.407 | 0.793 | 0.898 | 0.882 |
| valve1/15 | 0.556 | 0.556 | 0.556 | 0.452 | 0.632 | 0.671 | 0.933 | 0.842 | 0.842 | 0.908 |
| valve2/1 | 0.514 | 0.513 | 0.515 | 0.363 | 0.555 | 0.631 | 0.492 | 0.623 | 0.794 | 0.495 |

## Checks passed before scoring

- git tree clean
- frozen files in data/splits/ match manifest_hashes.json
- all three configs carry the recorded manifest hash, window and floor fraction
- std floor refit from the training files equals the configs'
- selection on the 7 validation files reproduces all three stored thresholds
- isolation forest refit: 21 files x 296 rows

