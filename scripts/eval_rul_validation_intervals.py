"""Validation-only coverage, width and interval score of split conformal and CQR for FD001 RUL.

Usage:
    uv run python scripts/eval_rul_validation_intervals.py --print   # show, write nothing
    uv run python scripts/eval_rul_validation_intervals.py           # write the report

Recomputes both methods at the frozen validation cuts from the committed configs, and refuses
unless the conformal quantiles recomputed on the calibration cuts equal the config's. Writes
reports/stage3_validation_intervals.md (exclusive create: never overwritten) and logs one run per
method to the MLflow experiment fd001-validation-intervals. Writing refuses on a dirty git tree, so
the commit in the report header is the code that ran. The MLflow comparison with the logged
selection runs is optional and reported in the header. Reads FD001 training files only; the test
split is not loaded. Validation figures are not held-out results.
"""

from __future__ import annotations

import argparse
import sys

from telltale.rul import final_eval as fe
from telltale.rul import validation_intervals as vi


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print", dest="print_only", action="store_true", help="write nothing")
    args = parser.parse_args(argv)
    try:
        vi.run(args.print_only)
    except (vi.Refused, fe.SelectionRecordError) as refusal:
        print(f"REFUSED. Nothing was written. Problems:\n{refusal}")
        return 1
    except FileExistsError as error:
        print(f"REFUSED. {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
