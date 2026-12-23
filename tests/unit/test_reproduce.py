import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from retention.cli import app
from retention.config import ConfigError, load_tolerance
from retention.reproduce import Tolerance, compare_folders, differences

TOL = Tolerance(relative=0.02, absolute=0.01)
EXACT = Tolerance(relative=0.0, absolute=0.0)
runner = CliRunner()

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=15,
)


def paths_of(a: Any, b: Any, tol: Tolerance = TOL) -> list[str]:
    return [d.path for d in differences(a, b, tol)]


@given(JSON)
def test_a_document_equals_itself(document: Any) -> None:
    assert not paths_of(document, document, EXACT)


@pytest.mark.parametrize(
    ("published", "rerun", "expected"),
    [
        ({"auc": 0.80}, {"auc": 0.809}, []),
        ({"auc": 0.80}, {"auc": 0.83}, ["auc"]),
        ({"pounds": 1000.0}, {"pounds": 1019.0}, []),
        ({"pounds": 1000.0}, {"pounds": 1030.0}, ["pounds"]),
        ({"a": [1.0, 5.0]}, {"a": [1.0, 9.0]}, ["a[1]"]),
        ({"a": [1.0]}, {"a": [1.0, 2.0]}, ["a.length"]),
        ({"a": 1}, {}, ["a"]),
        ({}, {"a": 1}, ["a"]),
        ({"status": "PASS"}, {"status": "FAIL"}, ["status"]),
        ({"a": None}, {"a": 0.0}, ["a"]),
    ],
)
def test_numbers_may_move_a_little_and_nothing_else(
    published: Any, rerun: Any, expected: list[str]
) -> None:
    assert paths_of(published, rerun) == expected


def test_a_flipped_verdict_is_never_close_enough() -> None:
    generous = Tolerance(relative=0.0, absolute=5.0)
    assert paths_of({"passed": True}, {"passed": False}, generous) == ["passed"]
    assert paths_of({"passed": True}, {"passed": 1}, generous) == ["passed"]


def test_provenance_and_sentences_are_not_compared_but_a_summary_table_is() -> None:
    old = {"provenance": {"git_commit": "a"}, "summary": "AUC 0.496"}
    new = {"provenance": {"git_commit": "b"}, "summary": "AUC 0.497"}
    assert not paths_of(old, new, EXACT)
    assert paths_of({"summary": {"auc": 0.5}}, {"summary": {"auc": 0.9}}) == ["summary.auc"]


def write(folder: Path, name: str, content: dict[str, Any]) -> None:
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(content))


def test_folders_must_hold_the_same_files(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    with pytest.raises(FileNotFoundError, match="no published results"):
        compare_folders(old, new, TOL)
    write(old, "bench.json", {"auc": 0.8})
    with pytest.raises(FileNotFoundError, match=r"did not produce bench\.json"):
        compare_folders(old, new, TOL)


def test_compare_command(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    write(old, "bench.json", {"auc": 0.8})
    r = runner.invoke(app, ["compare", str(old), str(new)])
    assert r.exit_code == 1
    assert "bench.json" in r.stderr
    write(new, "bench.json", {"auc": 0.801})
    r = runner.invoke(app, ["compare", str(old), str(new)])
    assert r.exit_code == 0, r.output
    assert "reproduced" in r.stdout
    r = runner.invoke(app, ["compare", "--exact", str(old), str(new)])
    assert r.exit_code == 2
    assert "published 0.8, rerun 0.801" in r.stdout


@pytest.mark.parametrize("values", [("1.0", "0.0"), ("-0.1", "0.0"), ("0.0", "-1.0")])
def test_tolerance_must_make_sense(tmp_path: Path, values: tuple[str, str]) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        f"[reproduction]\nrelative_tolerance = {values[0]}\nabsolute_tolerance = {values[1]}\n"
    )
    with pytest.raises(ConfigError, match="reproduction needs"):
        load_tolerance(path)
