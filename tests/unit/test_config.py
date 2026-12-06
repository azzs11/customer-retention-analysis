from pathlib import Path

import pytest

from retention.config import DEFAULT_CONFIG_PATH, ConfigError, StudyConfig, load_config


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "cfg.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_default_config_loads() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg.horizon_days == 90
    assert cfg.seed >= 0


def test_valid_custom_config(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, "[study]\nhorizon_days = 30\nseed = 1\n"))
    assert cfg == StudyConfig(horizon_days=30, seed=1)


def test_config_is_immutable() -> None:
    cfg = StudyConfig(horizon_days=90, seed=0)
    with pytest.raises(AttributeError):
        cfg.horizon_days = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[study]\nseed = 1\n", "missing required key 'study.horizon_days'"),
        ("[study]\nhorizon_days = 90\n", "missing required key 'study.seed'"),
        ("[study]\nhorizon_days = '90'\nseed = 1\n", "must be an integer, got str"),
        ("[study]\nhorizon_days = true\nseed = 1\n", "must be an integer, got bool"),
        ("[study]\nhorizon_days = 0\nseed = 1\n", "must be a positive integer"),
        ("[study]\nhorizon_days = 90\nseed = -1\n", "must be non-negative"),
        ("horizon_days = 90\n", "missing required table '[study]'"),
        ("study = 3\n", "missing required table '[study]'"),
        ("[study\n", "not valid TOML"),
    ],
)
def test_invalid_configs_fail_with_a_named_reason(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_config(write(tmp_path, body))


def test_missing_file_names_the_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.toml"
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(missing)


def test_data_config_loads() -> None:
    from retention.config import load_data_config

    cfg = load_data_config()
    assert cfg.url.startswith("https://")
    assert len(cfg.sha256) == 64
    assert "POST" in cfg.non_product_codes


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[cleaning]\n", "missing required table"),
        ("[source]\nurl='u'\nsha256='abc'\nmember='m'\n[cleaning]\n", "64-character hex"),
        ("[source]\nsha256='" + "a" * 64 + "'\nmember='m'\n[cleaning]\n", "'source.url' must be"),
        (
            "[source]\nurl='u'\nsha256='" + "a" * 64 + "'\nmember='m'\n[cleaning]\n"
            "non_product_codes=[1]\n",
            "list of strings",
        ),
    ],
)
def test_invalid_data_configs(tmp_path: Path, body: str, message: str) -> None:
    from retention.config import load_data_config

    with pytest.raises(ConfigError, match=message):
        load_data_config(write(tmp_path, body))


def test_audit_config_loads() -> None:
    from datetime import date

    from retention.config import load_audit_config

    cfg = load_audit_config()
    assert cfg.oracle_warn <= cfg.oracle_fail
    assert cfg.honest_cutoff == date(2011, 9, 10)


AUDIT_OK = (
    "derivation_fail=0.99\noracle_warn=0.9\noracle_fail=0.98\nshuffle_margin=0.05\n"
    "shuffle_folds=5\ntoo_good=0.98\nrefund_same_time_fail=0.02\n"
)
AUTOPSY_OK = "[autopsy]\nhonest_cutoff=2011-09-10\nlegacy_start=2010-12-01\n"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[audit]\n" + AUDIT_OK.replace("0.99", "1.5") + AUTOPSY_OK, "derivation_fail must be in"),
        (
            "[audit]\n" + AUDIT_OK.replace("oracle_warn=0.9", "oracle_warn=0.99") + AUTOPSY_OK,
            "must not exceed",
        ),
        ("[audit]\n" + AUDIT_OK.replace("0.05", "0.7") + AUTOPSY_OK, "shuffle_margin"),
        ("[audit]\n" + AUDIT_OK.replace("folds=5", "folds=1") + AUTOPSY_OK, "shuffle_folds"),
        (
            "[audit]\n" + AUDIT_OK.replace("too_good=0.98", "too_good='x'") + AUTOPSY_OK,
            "must be a number",
        ),
        ("[audit]\n" + AUDIT_OK + AUTOPSY_OK.replace("2011-09-10", "'2011-09-10'"), "TOML date"),
    ],
)
def test_invalid_audit_configs(tmp_path: Path, body: str, message: str) -> None:
    from retention.config import load_audit_config

    with pytest.raises(ConfigError, match=message):
        load_audit_config(write(tmp_path, body))


def test_bench_config_loads() -> None:
    from retention.config import load_bench_config

    cfg = load_bench_config()
    assert len(cfg.test_cutoffs) == 4
    assert cfg.budgets == (0.1, 0.2)


BENCH_OK = (
    "[bench]\ntest_cutoffs=[2011-03-01]\ntrain_start=2010-06-01\ntrain_step_days=30\n"
    "budgets=[0.1]\nece_bins=10\ntoo_good_auc=0.95\n"
)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("test_cutoffs=[2011-03-01]", "test_cutoffs=['x']", "list of TOML dates"),
        ("test_cutoffs=[2011-03-01]", "test_cutoffs=[]", "must not be empty"),
        ("test_cutoffs=[2011-03-01]", "test_cutoffs=[2010-01-01]", "after bench.train_start"),
        ("train_start=2010-06-01", "train_start='x'", "must be a TOML date"),
        ("budgets=[0.1]", "budgets=[1]", "list of numbers"),
        ("budgets=[0.1]", "budgets=[1.5]", "fractions"),
        ("ece_bins=10", "ece_bins=1", "ece_bins"),
    ],
)
def test_invalid_bench_configs(tmp_path: Path, old: str, new: str, message: str) -> None:
    from retention.config import load_bench_config

    with pytest.raises(ConfigError, match=message):
        load_bench_config(write(tmp_path, BENCH_OK.replace(old, new)))


def test_segment_config_loads_and_validates(tmp_path: Path) -> None:
    from retention.config import load_segment_config

    cfg = load_segment_config()
    assert cfg.k_min >= 3
    bad = (
        "[segments]\ncutoff=2011-09-10\nk_min=5\nk_max=3\nbootstrap=5\nari_target=0.7\n"
        "silhouette_sample=10\nmin_segment_share=0.02\n"
    )
    with pytest.raises(ConfigError, match="k_min <= k_max"):
        load_segment_config(write(tmp_path, bad))
    with pytest.raises(ConfigError, match="TOML date"):
        load_segment_config(write(tmp_path, bad.replace("2011-09-10", "'x'")))


def test_decision_config_loads_and_validates(tmp_path: Path) -> None:
    from retention.config import load_decision_config

    cfg = load_decision_config()
    assert 0.15 in cfg.save_rates
    ok = (
        "[decision]\neval_cutoff=2011-09-10\nlive_cutoff=2011-12-10\nsave_rates=[0.1]\n"
        "cost_per_contact=5.0\nbudgets=[0.1]\nreasons_per_customer=3\n"
    )
    for old, new, message in [
        ("save_rates=[0.1]", "save_rates=[]", "non-empty list of fractions"),
        ("cost_per_contact=5.0", "cost_per_contact=-1.0", "non-negative"),
        ("live_cutoff=2011-12-10", "live_cutoff='x'", "TOML date"),
    ]:
        with pytest.raises(ConfigError, match=message):
            load_decision_config(write(tmp_path, ok.replace(old, new)))
