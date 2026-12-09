# Frozen splits

Readable copy of the manifests in `data/splits/`, made 2026-12-08. The JSON files are the authority; if this page and a manifest disagree, the manifest wins and this page is wrong. Protocols and reasons are in [PRD.md](PRD.md) section 4 and [decisions.md](decisions.md).

Both manifests use **seed 2026**, written down before the script was run once per dataset. The first result was kept.

| Manifest | Created | SHA-256 |
| --- | --- | --- |
| `skab.json` | 2026-12-08 | `03b23c04b4bdc05dddcd4823a3818203bf58de98580f978e2509756aad6cb96f` |
| `cmapss_fd001.json` | 2026-12-08 | `7aa5c8822417205ede1dea13e175bac8df8dfd350f3fa7e4103163317b6d52ab` |

Check a hash with `(Get-FileHash data\splits\skab.json).Hash.ToLower()`. The hashes are also in `data/splits/manifest_hashes.json`, which `uv run pytest` checks.

## SKAB (35 files, protocol C)

| Split | Files | Ids |
| --- | --- | --- |
| train | 21 | `anomaly-free/anomaly-free`; `other/` 1, 2, 4, 5, 6, 7, 11, 14; `valve1/` 1, 2, 3, 4, 6, 7, 8, 11, 12, 13; `valve2/` 0, 3 |
| validation | 7 | `other/` 8, 10, 12; `valve1/` 0, 9, 14; `valve2/` 2 |
| test | 7 | `other/` 3, 9, 13; `valve1/` 5, 10, 15; `valve2/` 1 |

Each file is standardized with its first 100 rows, and those rows are never scored.

## C-MAPSS FD001 (100 training engines, by unit number)

| Split | Engines | Units |
| --- | --- | --- |
| fit | 60 | 1, 2, 3, 4, 6, 9, 12, 15, 20, 21, 24, 26, 27, 29, 31, 32, 34, 36, 37, 38, 39, 42, 45, 47, 49, 52, 54, 55, 56, 58, 59, 61, 62, 63, 64, 65, 66, 71, 72, 74, 75, 76, 77, 78, 79, 80, 81, 83, 84, 86, 87, 88, 89, 91, 92, 93, 94, 96, 97, 100 |
| validation | 20 | 7, 8, 10, 17, 18, 22, 28, 33, 35, 40, 44, 46, 48, 50, 51, 57, 60, 69, 82, 98 |
| calibration | 20 | 5, 11, 13, 14, 16, 19, 23, 25, 30, 41, 43, 53, 67, 68, 70, 73, 85, 90, 95, 99 |

The official test set (100 engines) is not split. The manifest records it by SHA-256:

| File | SHA-256 |
| --- | --- |
| `test_FD001.txt` | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| `RUL_FD001.txt` | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

Test unit numbers also run 1–100 but are different engines from the training units above.
