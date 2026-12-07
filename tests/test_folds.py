"""Tests for rentml.folds."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from rentml.folds import encoded_fold_predictions, extend_frozen_split, fold_predictions
from rentml.models import make_lgbm, make_te_lgbm, price_weights


def _data(n: int = 400, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "area": rng.uniform(30, 150, n),
            "rooms": rng.integers(1, 6, n).astype(float),
            "canton": rng.choice(["ZH", "BE", "LU"], n),
        }
    )
    y = 7 + 0.8 * np.log(X["area"] / 80) + rng.normal(0, 0.1, n)
    return X, y.to_numpy()


def test_parallel_folds_match_sequential_for_te_lgbm() -> None:
    X, y = _data()
    folds = list(KFold(4, shuffle=True, random_state=0).split(X))

    def factory() -> object:
        return make_te_lgbm(["area", "rooms"], ["canton"], {"n_estimators": 40}, ["area"])

    par = fold_predictions(factory, X, y, folds, parallel=True)
    seq = fold_predictions(factory, X, y, folds, parallel=False)
    assert len(par) == len(folds)
    for p, s, (_, val) in zip(par, seq, folds, strict=True):
        assert p.shape == val.shape
        np.testing.assert_array_equal(p, s)


def test_non_lgbm_model_and_single_fold_run_sequentially() -> None:
    X, y = _data()
    folds = list(KFold(3, shuffle=True, random_state=0).split(X))
    preds = fold_predictions(lambda: Ridge(), X[["area", "rooms"]], y, folds)
    assert [len(p) for p in preds] == [len(v) for _, v in folds]
    one = fold_predictions(lambda: make_lgbm({"n_estimators": 10}), X[["area"]], y, folds[:1])
    assert len(one) == 1 and np.isfinite(one[0]).all()


def test_sample_weight_matches_a_sequential_fit_per_fold() -> None:
    X, y = _data()
    X = X[["area", "rooms"]]
    folds = list(KFold(3, shuffle=True, random_state=0).split(X))
    w = price_weights(np.exp(y))
    preds = fold_predictions(lambda: make_lgbm({"n_estimators": 25}), X, y, folds, sample_weight=w)
    for pred, (tr, va) in zip(preds, folds, strict=True):
        expected = (
            make_lgbm({"n_estimators": 25})
            .fit(X.iloc[tr], y[tr], sample_weight=w[tr])
            .predict(X.iloc[va])
        )
        np.testing.assert_allclose(pred, expected, rtol=1e-12)  # threads change the summation


def test_sample_weight_length_is_checked() -> None:
    X, y = _data(120)
    folds = list(KFold(3, shuffle=True, random_state=0).split(X))
    with pytest.raises(ValueError, match="weights for"):
        fold_predictions(
            lambda: make_lgbm({"n_estimators": 5}),
            X[["area"]],
            y,
            folds,
            sample_weight=np.ones(5),
        )


def test_encoded_fold_predictions_match_a_sequential_loop() -> None:
    X, y = _data()
    X = X[["area", "rooms"]]
    folds = list(KFold(4, shuffle=True, random_state=0).split(X))
    mats = [(X.iloc[tr], X.iloc[va]) for tr, va in folds]

    def factory() -> object:
        return make_lgbm({"n_estimators": 30})

    preds = encoded_fold_predictions(factory, mats, y, folds)
    for pred, (tr, va) in zip(preds, folds, strict=True):
        expected = factory().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
        np.testing.assert_array_equal(pred, expected)


def test_encoded_fold_predictions_rejects_mismatched_folds() -> None:
    X, y = _data()
    folds = list(KFold(3, shuffle=True, random_state=0).split(X))
    with pytest.raises(ValueError, match="matrix pairs"):
        encoded_fold_predictions(lambda: Ridge(), [(X, X)], y, folds)


def test_extend_frozen_split_keeps_test_side() -> None:
    frozen = pd.Series(["train", "test", "calib", "train"], index=[1, 2, 3, 4])
    new = pd.DataFrame({"object_id": ["o1", "o3", "o5"]}, index=[1, 3, 5])
    members = pd.Series(["o1", "o1", "o3", "o5", "o5"], index=[1, 2, 3, 5, 6])
    out = extend_frozen_split(frozen, new, members)
    assert out.tolist() == ["test", "calib", "train"]  # o1 merged a test listing; o5 is new
    assert out.name == "split" and out.index.tolist() == [1, 3, 5]
