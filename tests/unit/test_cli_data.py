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
        "CLEAN_REPORT": "results/cleaning.json",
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
    assert '"provenance"' in paths.CLEAN_REPORT.read_text()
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


@pytest.mark.usefixtures("data_dir")
def test_audit_needs_data() -> None:
    r = runner.invoke(app, ["audit"])
    assert r.exit_code == 1
    assert "retention fetch" in r.stderr


def test_audit_writes_results(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace
    from datetime import date

    import retention.config as config
    from retention.data.clean import clean
    from tests.factories import synthetic_shop

    shop = synthetic_shop(n_customers=200)
    paths.RAW_PARQUET.parent.mkdir(parents=True)
    paths.CLEAN_PARQUET.parent.mkdir(parents=True)
    shop.write_parquet(paths.RAW_PARQUET)
    clean(shop, config.load_data_config())[0].write_parquet(paths.CLEAN_PARQUET)
    out = data_dir / "results" / "autopsy.json"
    monkeypatch.setattr(paths, "AUTOPSY_JSON", out)
    real = config.load_audit_config()
    monkeypatch.setattr(
        config,
        "load_audit_config",
        lambda: replace(real, honest_cutoff=date(2011, 1, 1), legacy_start=date(2010, 1, 1)),
    )
    r = runner.invoke(app, ["audit"])
    assert r.exit_code == 0, r.output
    assert "legacy (original pipeline): FAIL" in r.stdout
    assert '"provenance"' in out.read_text()


def test_bench_command(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import retention.config as config
    from retention.data.clean import clean
    from tests.bench.conftest import BENCH
    from tests.factories import synthetic_shop

    r = runner.invoke(app, ["bench"])
    assert r.exit_code == 1
    paths.CLEAN_PARQUET.parent.mkdir(parents=True)
    clean(synthetic_shop(n_customers=250, seed=5), config.load_data_config())[0].write_parquet(
        paths.CLEAN_PARQUET
    )
    out = data_dir / "results" / "bench.json"
    monkeypatch.setattr(paths, "BENCH_JSON", out)
    monkeypatch.setattr(config, "load_bench_config", lambda: BENCH)
    r = runner.invoke(app, ["bench"])
    assert r.exit_code == 0, r.output
    assert "recency rule" in r.stdout
    assert '"verdict"' in out.read_text()


def test_segments_command(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    import retention.config as config
    from retention.data.clean import clean
    from retention.segments import SegmentConfig
    from tests.factories import synthetic_shop

    r = runner.invoke(app, ["segments"])
    assert r.exit_code == 1
    paths.CLEAN_PARQUET.parent.mkdir(parents=True)
    clean(synthetic_shop(n_customers=250, seed=5), config.load_data_config())[0].write_parquet(
        paths.CLEAN_PARQUET
    )
    out = data_dir / "results" / "segments.json"
    monkeypatch.setattr(paths, "SEGMENTS_JSON", out)
    monkeypatch.setattr(
        config,
        "load_segment_config",
        lambda: SegmentConfig(date(2011, 1, 1), 3, 4, 3, 0.7, 500, 0.02),
    )
    r = runner.invoke(app, ["segments"])
    assert r.exit_code == 0, r.output
    assert "chosen k=" in r.stdout
    assert '"original_method"' in out.read_text()
    assert '"provenance"' in out.read_text()


def test_decide_command(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import retention.config as config
    from retention.data.clean import clean
    from tests.bench.conftest import BENCH
    from tests.decide.test_engine import CFG
    from tests.factories import synthetic_shop

    r = runner.invoke(app, ["decide"])
    assert r.exit_code == 1
    paths.CLEAN_PARQUET.parent.mkdir(parents=True)
    clean(synthetic_shop(n_customers=300, seed=5), config.load_data_config())[0].write_parquet(
        paths.CLEAN_PARQUET
    )
    for name, rel in {
        "DECISION_JSON": "results/decision.json",
        "ARTIFACTS_DIR": "artifacts",
        "MODEL_DIR": "artifacts/model",
        "LIVE_SCORES": "artifacts/scores.parquet",
    }.items():
        monkeypatch.setattr(paths, name, data_dir / rel)
    monkeypatch.setattr(config, "load_bench_config", lambda: BENCH)
    monkeypatch.setattr(config, "load_decision_config", lambda: CFG)
    r = runner.invoke(app, ["decide"])
    assert r.exit_code == 0, r.output
    assert "both naive policies" in r.stdout
    assert (data_dir / "artifacts/model/lightgbm.txt").exists()
