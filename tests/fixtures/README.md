# Test fixtures

Every file here is synthetic: tiny, hand-written, with invented values. Each one copies only the
format of the real dataset (separator, header, column count, number formatting), never its
contents. Real data lives in `data/raw/` and is never used by tests.

- `skab/`: valid SKAB-format files, including the anomaly-free layout (no label columns).
- `skab_bad/`: malformed SKAB-format files that the loader must reject.
- `cmapss/`: valid C-MAPSS-format train, test and RUL files for a few tiny invented engines.
