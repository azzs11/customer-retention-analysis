"""The dashboard renders from committed results only, and refuses to show numbers it should not."""

import ast
import json
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app" / "streamlit_app.py"
PAGES = ["briefing", "case_001", "benchmark", "customer", "segments", "about"]


def run(page: str, results: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("RETENTION_RESULTS_DIR", str(results))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    if page != "briefing":
        at.switch_page(f"pages/{page}.py").run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page: str, monkeypatch: pytest.MonkeyPatch) -> None:
    at = run(page, ROOT / "results", monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title


def test_contact_cap_changes_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    at = run("briefing", ROOT / "results", monkeypatch)
    before = at.dataframe[0].value.shape[0]
    at.slider[0].set_value(200).run()
    assert at.dataframe[0].value.shape[0] == 200 < before


def test_missing_results_name_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = run("briefing", tmp_path, monkeypatch)
    assert any("uv run retention decide" in h.proto.body for h in at.get("html"))
    assert any("troubleshooting.md#the-app-says" in h.proto.body for h in at.get("html"))


def test_failed_audit_hides_the_planner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for f in (ROOT / "results").iterdir():
        if f.is_file():
            shutil.copy(f, tmp_path / f.name)
    autopsy = json.loads((tmp_path / "autopsy.json").read_text())
    autopsy["audit"]["honest"]["passed"] = False
    (tmp_path / "autopsy.json").write_text(json.dumps(autopsy))
    at = run("briefing", tmp_path, monkeypatch)
    assert any("leakage audit failed" in h.proto.body for h in at.get("html"))
    assert not at.dataframe


def test_app_never_imports_training_code() -> None:
    allowed = {"retention.decide.budget"}
    for path in (ROOT / "app").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("retention")
            ):
                assert node.module in allowed, f"{path.name} imports {node.module}"
