"""Validation-only faithfulness of the SHAP explanations (RUL and anomaly), under the fixed rule.

Usage:
    uv run python scripts/eval_faithfulness.py --print   # show the report, write nothing
    uv run python scripts/eval_faithfulness.py           # log to MLflow and write the report

Replaces the top-3 SHAP columns with their training medians and compares the output change with
3 random columns, on the 100 FD001 validation cuts and on the selected SKAB validation alarms.
Writes reports/stage4_validation_faithfulness.md (exclusive create: never overwritten) and logs
one run per model to the MLflow experiment stage4-faithfulness. Writing refuses on a dirty git
tree, so the commit in the report header is the code that ran. Reads FD001 training files and
SKAB training and validation files; no test file. Not a held-out result.
"""

from __future__ import annotations

import argparse
import sys

from telltale.explain import faithfulness_report as report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print", dest="print_only", action="store_true", help="write nothing")
    args = parser.parse_args(argv)
    try:
        text = report.run(args.print_only)
    except (RuntimeError, FileExistsError) as refusal:
        print(f"REFUSED. Nothing was written. {refusal}")
        return 1
    if args.print_only:
        print(text)
    else:
        print(f"Wrote {report.REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
