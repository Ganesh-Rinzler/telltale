"""Tests for the FD001 final-scoring entry point and the source scan that protects it.

The loader tests use the synthetic fixtures in tests/fixtures/cmapss: train units 1, 2, 3 run
4, 3 and 5 cycles; test units 1 and 2 stop after 3 and 4 cycles; the RUL file holds 10 and 7.
"""

import ast
import hashlib
import shutil
from pathlib import Path

import pytest

from telltale.config import SPLITS_DIR
from telltale.data import splits
from telltale.data.final_test import CYCLE_FILE, RUL_FILE, load_final_test, pinned_hashes

FIXTURES = Path(__file__).parent / "fixtures" / "cmapss"
ROOT = Path(__file__).resolve().parents[1]

EXPECTED_COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
    + ["rul"]
)


def _pins(root: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (CYCLE_FILE, RUL_FILE)
    }


def _row(unit: int, cycle: int) -> str:
    return " ".join([str(unit), str(cycle), *["1.0"] * 24]) + "  \n"


def _write(folder: Path, name: str, lines: list[str]) -> None:
    (folder / name).write_text("".join(lines), encoding="ascii")


# --- the entry point ---


def test_final_test_returns_uncapped_rul_and_the_loader_columns() -> None:
    df = load_final_test(FIXTURES, pinned=_pins(FIXTURES))
    assert list(df.columns) == EXPECTED_COLUMNS
    assert df["unit"].tolist() == [1] * 3 + [2] * 4
    assert df["rul"].tolist() == [12, 11, 10] + [10, 9, 8, 7]  # last cycle equals the file value
    assert df["rul"].dtype == "int64"


def test_rul_lines_follow_ascending_unit_order_not_file_order(tmp_path: Path) -> None:
    # Unit 2 comes first in the file; the first RUL line must still belong to unit 1.
    _write(tmp_path, CYCLE_FILE, [_row(2, 2), _row(2, 1), _row(1, 1)])
    _write(tmp_path, RUL_FILE, ["50\n", "90\n"])
    df = load_final_test(tmp_path, pinned=_pins(tmp_path))
    assert df[["unit", "cycle", "rul"]].values.tolist() == [[1, 1, 50], [2, 1, 91], [2, 2, 90]]


def test_a_changed_byte_is_refused_before_parsing(tmp_path: Path) -> None:
    for name in (CYCLE_FILE, RUL_FILE):
        shutil.copy(FIXTURES / name, tmp_path / name)
    pins = _pins(tmp_path)
    # Make the RUL file unparseable: if the hash check came second, the error would be a parse one.
    (tmp_path / RUL_FILE).write_text("not a number\n", encoding="ascii")
    with pytest.raises(ValueError, match="does not match the SHA-256"):
        load_final_test(tmp_path, pinned=pins)


def test_missing_file_and_missing_pin(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_cmapss.py"):
        load_final_test(tmp_path, pinned={})
    shutil.copy(FIXTURES / CYCLE_FILE, tmp_path / CYCLE_FILE)
    shutil.copy(FIXTURES / RUL_FILE, tmp_path / RUL_FILE)
    with pytest.raises(ValueError, match="No pinned SHA-256"):
        load_final_test(tmp_path, pinned={CYCLE_FILE: _pins(tmp_path)[CYCLE_FILE]})


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (["10\n"], "2 units"),
        (["10\n", "7\n", "3\n"], "2 units"),
        (["10\n", "-7\n"], "non-negative"),
        (["10 1\n", "7 1\n"], "expected 1 column"),
    ],
)
def test_bad_rul_file(tmp_path: Path, lines: list[str], message: str) -> None:
    _write(tmp_path, CYCLE_FILE, [_row(1, 1), _row(2, 1)])
    _write(tmp_path, RUL_FILE, lines)
    with pytest.raises(ValueError, match=message):
        load_final_test(tmp_path, pinned=_pins(tmp_path))


def test_default_pins_come_from_the_frozen_manifest() -> None:
    pins = pinned_hashes()
    manifest = splits.load_manifest(SPLITS_DIR / "cmapss_fd001.json", expected_ids=None)
    assert pins == manifest["final_test"]
    assert set(pins) == {CYCLE_FILE, RUL_FILE}


# --- the source scan ---

# Files that may name the raw test files: the entry point, the manifest code (hashes only),
# the download script (writes files, never parses them) and the manifest script (reads hashes).
NAME_ALLOWED = {
    "src/telltale/data/final_test.py",
    "src/telltale/data/splits.py",
    "scripts/download_cmapss.py",
    "scripts/make_splits.py",
}
# Files that may import the entry point: itself, and final-scoring scripts named final_eval_*.py.
LOADERS = {"load_cmapss", "count_units"}
FORBIDDEN_FRAGMENTS = ("test_FD", "RUL_")


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def _may_import_entry_point(rel: str) -> bool:
    path = Path(rel)
    return rel == "src/telltale/data/final_test.py" or (
        path.parts[0] == "scripts" and path.name.startswith("final_eval_")
    )


def _call_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def find_violations(source: str, rel: str) -> list[str]:
    """Reasons the source (at repo-relative path rel) touches FD001 test data improperly."""
    tree = ast.parse(source)
    docstrings = _docstring_nodes(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) in LOADERS:
            values = [*node.args, *(keyword.value for keyword in node.keywords)]
            if any(isinstance(v, ast.Constant) and v.value == "test" for v in values):
                found.append(f"{rel}:{node.lineno}: {_call_name(node)} called with 'test'")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and rel not in NAME_ALLOWED
            and any(fragment in node.value for fragment in FORBIDDEN_FRAGMENTS)
        ):
            found.append(f"{rel}:{node.lineno}: names a raw test file ({node.value!r})")
        imports_it = (
            isinstance(node, ast.ImportFrom)
            and (
                node.module == "telltale.data.final_test"
                or (
                    node.module == "telltale.data"
                    and any(a.name == "final_test" for a in node.names)
                )
            )
        ) or (
            isinstance(node, ast.Import)
            and any(a.name == "telltale.data.final_test" for a in node.names)
        )
        if imports_it and not _may_import_entry_point(rel):
            found.append(f"{rel}:{node.lineno}: imports telltale.data.final_test")
    return found


def test_no_code_in_src_or_scripts_loads_test_data_outside_the_entry_point() -> None:
    problems = []
    for folder in ("src", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            problems += find_violations(path.read_text(encoding="utf-8"), rel)
    assert problems == []


def test_the_name_allow_list_names_real_files() -> None:
    for rel in NAME_ALLOWED:
        assert (ROOT / rel).is_file(), rel


@pytest.mark.parametrize(
    "source",
    [
        'from telltale.data.cmapss import load_cmapss\nload_cmapss("FD001", "test")',
        "import telltale.data.cmapss as c\nc.count_units('FD001', split='test')",
        'name = "test_FD001.txt"',
        'path = root / f"RUL_{subset}.txt"',
        "from telltale.data.final_test import load_final_test",
        "from telltale.data import final_test",
        "import telltale.data.final_test",
    ],
)
def test_the_scan_catches_each_forbidden_pattern(source: str) -> None:
    assert find_violations(source, "src/telltale/anomaly/x.py") != []
    assert find_violations(source, "scripts/other.py") != []


def test_the_scan_allows_the_planned_uses() -> None:
    entry = "from telltale.data.final_test import load_final_test"
    assert find_violations(entry, "scripts/final_eval_rul.py") == []
    assert find_violations('f = "RUL_FD001.txt"', "scripts/download_cmapss.py") == []
    assert find_violations('load_cmapss("FD001", "train")', "scripts/any.py") == []
    docstring = '"""Mentions RUL_FD001.txt and test_FD001.txt."""\nx = 1'
    assert find_violations(docstring, "src/telltale/any.py") == []
