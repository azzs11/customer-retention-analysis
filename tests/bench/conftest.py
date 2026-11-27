from datetime import date

import polars as pl
import pytest

from retention.config import (
    AuditConfig,
    BenchConfig,
    StudyConfig,
    load_audit_config,
    load_data_config,
)
from retention.data.clean import clean
from tests.factories import synthetic_shop

STUDY = StudyConfig(horizon_days=90, seed=7)
BENCH = BenchConfig(
    test_cutoffs=(date(2011, 1, 1), date(2011, 3, 1)),
    train_start=date(2010, 5, 1),
    train_step_days=30,
    budgets=(0.1, 0.2),
    ece_bins=10,
    too_good_auc=0.95,
)


@pytest.fixture(scope="session")
def tx() -> pl.DataFrame:
    return clean(synthetic_shop(n_customers=400, seed=5), load_data_config())[0]


@pytest.fixture(scope="session")
def audit_cfg() -> AuditConfig:
    return load_audit_config()
