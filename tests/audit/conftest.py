from datetime import datetime, timedelta

import polars as pl
import pytest

from retention.config import AuditConfig, load_audit_config, load_data_config
from retention.data.clean import clean
from retention.eval.labels import churn_labels
from retention.features.build import build
from tests.factories import synthetic_shop

CUTOFF = datetime(2011, 1, 1)
HORIZON = 90


@pytest.fixture(scope="session")
def cfg() -> AuditConfig:
    return load_audit_config()


@pytest.fixture(scope="session")
def shop_raw() -> pl.DataFrame:
    return synthetic_shop()


@pytest.fixture(scope="session")
def shop(shop_raw: pl.DataFrame) -> pl.DataFrame:
    return clean(shop_raw, load_data_config())[0]


@pytest.fixture(scope="session")
def clean_xy(shop: pl.DataFrame) -> tuple[pl.DataFrame, pl.Series]:
    """A leak-free feature table and forward label: every check must pass on it."""
    x = build(shop, CUTOFF)
    y = churn_labels(shop, x["customer_id"], CUTOFF, HORIZON)["churned"]
    return x, y


def future_window() -> tuple[datetime, datetime]:
    return CUTOFF, CUTOFF + timedelta(days=HORIZON)
