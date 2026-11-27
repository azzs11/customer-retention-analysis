from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from retention import paths
from retention.cli import app
from tests.factories import raw

runner = CliRunner()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, rel in {
        "RAW_ZIP": "raw/a.zip",
        "RAW_PARQUET": "raw/a.parquet",
        "CLEAN_PARQUET": "clean/t.parquet",
        "CLEAN_REPORT": "clean/r.json",
        "FEATURES_DIR": "features",
    }.items():
        monkeypatch.setattr(paths, name, tmp_path / rel)
    return tmp_path


@pytest.mark.usefixtures("data_dir")
def test_clean_and_features_need_their_inputs() -> None:
    r = runner.invoke(app, ["clean"])
    assert r.exit_code == 1
    assert "retention fetch" in r.stderr
    r = runner.invoke(app, ["features", "--cutoff", "2010-02-01"])
    assert r.exit_code == 1
    assert "retention clean" in r.stderr


def test_clean_then_features(data_dir: Path) -> None:
    paths.RAW_PARQUET.parent.mkdir(parents=True)
    raw(
        [
            ("100001", "22423", 2, "2010-01-01 10:00", 2.5, 1),
            ("C100002", "22423", -1, "2010-01-02 10:00", 2.5, 1),
        ]
    ).write_parquet(paths.RAW_PARQUET)
    r = runner.invoke(app, ["clean"])
    assert r.exit_code == 0, r.output
    assert paths.CLEAN_REPORT.exists()
    r = runner.invoke(app, ["features", "--cutoff", "2010-02-01"])
    assert r.exit_code == 0, r.output
    f = pl.read_parquet(data_dir / "features" / "features_2010-02-01.parquet")
    assert f["net_revenue"].to_list() == [2.5]


@pytest.mark.usefixtures("data_dir")
def test_fetch_reports_checksum_errors(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.zip"
    bogus.write_bytes(b"not the dataset")
    r = runner.invoke(app, ["fetch", "--from-file", str(bogus)])
    assert r.exit_code == 1
    assert "checksum mismatch" in r.stderr
