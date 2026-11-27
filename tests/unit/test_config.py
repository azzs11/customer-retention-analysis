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
