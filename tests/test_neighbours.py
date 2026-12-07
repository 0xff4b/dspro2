"""Tests for the neighbour price block (rentml.neighbours)."""

import numpy as np
import pandas as pd
import pytest

from rentml.neighbours import NeighbourPrice, make_neighbour_te_lgbm


def listings(east: list[float], rate: list[float], area: float | list[float] = 50.0,
             **cols: list) -> pd.DataFrame:  # fmt: skip
    """Listings on a west-east line whose log price per m² is ``rate``."""
    area = np.broadcast_to(np.asarray(area, float), (len(east),))
    price = area * np.exp(np.asarray(rate, float))
    return pd.DataFrame({"east": east, "north": 0.0, "area": area, "price": price, **cols})


def test_reference_median_and_distance() -> None:
    ref = listings([0, 10, 20, 30, 1000], [1, 2, 3, 4, 100])
    query = listings([12], [0])
    block = NeighbourPrice(prefix="nb", reference=ref, ks=(3, 5)).fit(query)
    out = block.transform(query)
    assert list(out.columns) == ["nb_k3", "nb_k5", "nb_logdist3"]
    # nearest three: east 10, 20 and 0 (rates 2, 3, 1); all five: median 3
    assert out.loc[0, "nb_k3"] == pytest.approx(2.0)
    assert out.loc[0, "nb_k5"] == pytest.approx(3.0)
    assert out.loc[0, "nb_logdist3"] == pytest.approx(np.log1p(12.0))


def test_same_group_is_never_a_neighbour() -> None:
    ref = listings([0, 10, 20], [1, 2, 3], grp=[7, 8, 9])
    query = listings([1], [0], grp=[7])
    out = NeighbourPrice(reference=ref, ks=(1,), group_col="grp").fit(query).transform(query)
    assert out.iloc[0, 0] == pytest.approx(2.0)  # east 0 shares group 7 and is skipped
    assert out.iloc[0, 1] == pytest.approx(np.log1p(9.0))


def test_own_market_cross_fitting_hides_own_price() -> None:
    rng = np.random.default_rng(0)
    rate = rng.normal(3.0, 1.0, 40)
    X = listings(list(np.arange(40) * 10.0), list(rate))
    y = np.log(X["price"].to_numpy())
    block = NeighbourPrice(ks=(1,), n_folds=5, random_state=0)
    train_feat = block.fit_transform(X, y).iloc[:, 0].to_numpy()
    assert not np.isclose(train_feat, rate).any()
    assert np.isin(np.round(train_feat, 9), np.round(rate, 9)).all()
    # new rows see every training row: a row at the same place gets that row's own price
    assert block.transform(X).iloc[:, 0].to_numpy() == pytest.approx(rate)


def test_missing_coordinates_and_few_neighbours() -> None:
    ref = listings([0, 10], [1, 3])
    query = listings([5, np.nan], [0, 0])
    out = NeighbourPrice(reference=ref, ks=(5,)).fit(query).transform(query)
    assert out.iloc[0, 0] == pytest.approx(2.0)  # median of the two available neighbours
    assert np.isnan(out.iloc[0, 1])  # no fifth neighbour, no distance
    assert out.iloc[1].isna().all()


def test_own_market_needs_prices() -> None:
    X = listings([0, 10], [1, 2])
    with pytest.raises(ValueError, match="log prices"):
        NeighbourPrice().fit(X)


def test_no_usable_neighbour_raises() -> None:
    ref = listings([np.nan], [1])
    with pytest.raises(ValueError, match="No neighbour"):
        NeighbourPrice(reference=ref).fit(listings([0], [0]))


def test_adjustment_removes_the_size_mix() -> None:
    small, large = [0, 1, 2, 3, 4], [1000, 1001, 1002, 1003, 1004]
    area = [30.0] * 5 + [120.0] * 5
    rate = 3.0 - 0.4 * np.log(area)  # same location level, pure size effect
    ref = listings(small + large, list(rate), area, log_area=list(np.log(area)))
    query = listings([2, 1002], [0, 0])
    raw = NeighbourPrice(reference=ref, ks=(3,)).fit(query).transform(query).iloc[:, 0]
    adjusted = (NeighbourPrice(reference=ref, ks=(3,), adjust_cols=("log_area",)).fit(query)
                .transform(query).iloc[:, 0])  # fmt: skip
    assert raw.iloc[0] != pytest.approx(raw.iloc[1])
    assert adjusted.iloc[0] == pytest.approx(adjusted.iloc[1])


def test_adjustment_needs_complete_rows() -> None:
    ref = listings([0, 10], [1, 2], log_area=[np.nan, np.nan])
    block = NeighbourPrice(reference=ref, adjust_cols=("log_area",))
    with pytest.raises(ValueError, match="Too few complete rows"):
        block.fit(listings([0], [0]))


def test_input_columns_by_source() -> None:
    own = NeighbourPrice(group_col="grp", adjust_cols=("log_area",))
    other = NeighbourPrice(reference=listings([0], [1]), group_col="grp")
    assert own.input_columns() == ["east", "north", "area", "log_area", "grp"]
    assert other.input_columns() == ["east", "north", "grp"]


def test_pipeline_fits_and_keeps_groups_out_of_the_trees() -> None:
    rng = np.random.default_rng(1)
    n = 300
    east = rng.uniform(0, 5000, n)
    rate = 3.0 + east / 5000 + rng.normal(0, 0.1, n)
    X = listings(list(east), list(rate), list(rng.uniform(30, 150, n)),
                 canton=rng.choice(["A", "B", "C"], n), grp=np.arange(n) // 2)  # fmt: skip
    ref = listings(list(rng.uniform(0, 5000, 100)), list(rng.normal(8.0, 0.2, 100)))
    blocks = [NeighbourPrice("knn_own", ks=(5, 20), group_col="grp"),
              NeighbourPrice("knn_ref", reference=ref, ks=(5,))]  # fmt: skip
    params = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5, "verbose": -1}
    pipe = make_neighbour_te_lgbm(["area", "east", "north"], ["canton"], blocks, params, ("area",))
    y = np.log(X["price"].to_numpy())
    pipe.fit(X, y)
    matrix = pipe[:-1].transform(X)
    assert {"knn_own_k5", "knn_own_k20", "knn_ref_k5", "knn_ref_logdist5"} <= set(matrix.columns)
    assert "grp" not in matrix.columns
    assert np.isfinite(pipe.predict(X)).all()


def test_pipeline_rejects_duplicate_prefixes() -> None:
    blocks = [NeighbourPrice("knn"), NeighbourPrice("knn")]
    with pytest.raises(ValueError, match="distinct prefixes"):
        make_neighbour_te_lgbm(["area"], ["canton"], blocks)
