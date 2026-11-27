from datetime import date

import numpy as np
import polars as pl
import pytest

from retention.config import load_data_config
from retention.data.clean import clean
from retention.segments import (
    SegmentConfig,
    bootstrap_ari,
    choose_k,
    name_segments,
    rfm_matrix,
    segment,
)
from tests.factories import synthetic_shop

CFG = SegmentConfig(
    cutoff=date(2011, 1, 1),
    k_min=2,
    k_max=5,
    bootstrap=5,
    ari_target=0.7,
    silhouette_sample=1000,
    min_segment_share=0.02,
)


def blobs(centres: list[tuple[float, float, float]], n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.3, (n, 3)) for c in centres])


def test_choose_k_finds_well_separated_groups() -> None:
    x = blobs([(0, 0, 0), (4, 0, 0), (0, 4, 0)], 150, seed=0)
    k, table = choose_k(x, CFG, seed=1)
    assert k == 3
    assert next(r for r in table if r["k"] == 3)["ari_mean"] > 0.95


def test_tiny_outlier_clusters_are_never_chosen_when_an_alternative_exists() -> None:
    base = blobs([(0, 0, 0), (5, 0, 0), (0, 5, 0)], 300, seed=2)
    x = np.vstack([base, np.full((3, 3), 40.0)])  # three extreme customers
    k, table = choose_k(x, CFG, seed=1)
    floor = CFG.min_segment_share * x.shape[0]
    admissible = [r for r in table if r["smallest_segment"] >= floor and r["ari_mean"] >= 0.7]
    chosen = next(r for r in table if r["k"] == k)
    if admissible:
        assert chosen in admissible
    else:  # every k isolated the outliers: fall back to the most stable and report it
        assert chosen["ari_mean"] == max(r["ari_mean"] for r in table)


def test_bootstrap_ari_is_high_for_stable_structure() -> None:
    x = blobs([(0, 0, 0), (6, 6, 6)], 100, seed=3)
    assert min(bootstrap_ari(x, 2, 5, seed=0)) > 0.95


def test_log_scaling_tames_skewed_spend() -> None:
    f = pl.DataFrame(
        {
            "recency_days": [1, 2, 3, 4],
            "frequency": [1, 1, 2, 2],
            "net_revenue": [10.0, 20.0, 30.0, 1e6],
        }
    )
    raw_spread = rfm_matrix(f, log=False)[:, 2]
    log_spread = rfm_matrix(f)[:, 2]
    assert raw_spread.max() > log_spread.max()


def test_names_are_unique_and_follow_the_statistics() -> None:
    population = pl.DataFrame(
        {
            "recency_days": list(range(1, 301)),
            "frequency": list(range(1, 301)),
            "net_revenue": [float(v) for v in range(1, 301)],
        }
    )
    profiles = pl.DataFrame(
        {
            "median_recency_days": [10.0, 290.0, 290.0, 290.0],
            "median_frequency": [290.0, 10.0, 10.0, 10.0],
            "median_net_revenue": [290.0, 10.0, 150.0, 150.0],
        }
    )
    names = name_segments(profiles, population)
    assert names[0] == "Champions"
    assert names[1] == "Lost (low spend)"
    assert len(set(names)) == 4
    assert names[2].startswith("Lost (mid spend)")


@pytest.mark.parametrize("seed", [0])
def test_segment_end_to_end_is_reproducible(seed: int) -> None:
    tx = clean(synthetic_shop(n_customers=300, seed=4), load_data_config())[0]
    a = segment(tx, CFG, 90, seed)
    b = segment(tx, CFG, 90, seed)
    assert a == b
    assert sum(s["customers"] for s in a["segments"]) == a["customers"]
    assert len({s["name"] for s in a["segments"]}) == a["k"]
    assert pytest.approx(sum(s["revenue_share"] for s in a["segments"]), abs=1e-3) == 1.0
    assert a["original_method"]["segment_sizes"] == sorted(a["original_method"]["segment_sizes"])
