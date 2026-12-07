"""Fold-parallel cross-validation for LightGBM models, and carrying a frozen split forward.

On the ~30k-row listing tables a single LightGBM fit barely profits from more than 4-8
threads (16 threads are slower than 8), so the cores are better spent training the CV folds
side by side with one or two threads each. LightGBM releases the GIL inside its C++ calls, hence
a thread pool suffices and no data is copied. The predictions are identical to a sequential
loop: every fold gets its own seeded model and LightGBM's result does not depend on
``n_jobs``.
"""

import os
from collections.abc import Callable, Sequence
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

Folds = Sequence[tuple[np.ndarray, np.ndarray]]

MAX_THREADS_PER_FOLD = 2


class _Regressor(Protocol):
    def fit(self, X: pd.DataFrame, y: np.ndarray, **kwargs: object) -> object: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


def weight_kwargs(model: object, weights: np.ndarray | None) -> dict[str, np.ndarray]:
    """Fit keyword for row weights: plain for LightGBM, ``<step>__sample_weight`` in a Pipeline.

    scikit-learn pipelines do not route an unprefixed ``sample_weight`` to their final step
    (metadata routing is off in this project), so the step name has to be part of the key.
    """
    if weights is None:
        return {}
    if isinstance(model, Pipeline):
        return {f"{model.steps[-1][0]}__sample_weight": weights}
    return {"sample_weight": weights}


def _lgbm_step(model: object) -> lgb.LGBMModel | None:
    final = model[-1] if isinstance(model, Pipeline) else model
    return final if isinstance(final, lgb.LGBMModel) else None


def fold_predictions(
    factory: Callable[[], _Regressor],
    X: pd.DataFrame,
    y: np.ndarray,
    folds: Folds,
    parallel: bool = True,
    sample_weight: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Validation predictions of a fresh ``factory()`` model per ``(train, val)`` fold.

    Folds run in parallel only if the model is LightGBM (bare or as the last pipeline step);
    each then trains with ``cpu_count // n_folds`` threads, at most
    ``MAX_THREADS_PER_FOLD``. Other models run sequentially.

    Args:
        factory: Builds an unfitted model.
        X: Features; folds index rows by position.
        y: Target as an array.
        folds: Positional ``(train, val)`` index pairs.
        parallel: False forces the sequential loop.
        sample_weight: Optional row weights (same length as ``y``), sliced per training fold.

    Returns:
        One prediction array per fold, in fold order.
    """
    if sample_weight is not None and len(sample_weight) != len(y):
        raise ValueError(f"{len(sample_weight)} weights for {len(y)} rows")
    n_folds = len(folds)
    # More than 2 threads per fold lost time in benchmarks (OpenMP teams contend for cores).
    threads = max(1, min(MAX_THREADS_PER_FOLD, (os.cpu_count() or 1) // max(n_folds, 1)))
    use_threads = parallel and n_folds > 1 and _lgbm_step(factory()) is not None

    def run(train_idx: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
        model = factory()
        if use_threads:
            _lgbm_step(model).set_params(n_jobs=threads)
        weights = None if sample_weight is None else sample_weight[train_idx]
        model.fit(X.iloc[train_idx], y[train_idx], **weight_kwargs(model, weights))
        return np.asarray(model.predict(X.iloc[val_idx]))

    if not use_threads:
        return [run(train_idx, val_idx) for train_idx, val_idx in folds]
    jobs = (delayed(run)(train_idx, val_idx) for train_idx, val_idx in folds)
    return Parallel(n_jobs=n_folds, backend="threading")(jobs)


def encoded_fold_predictions(
    factory: Callable[[], _Regressor],
    mats: Sequence[tuple[pd.DataFrame, pd.DataFrame]],
    y: np.ndarray,
    folds: Folds,
) -> list[np.ndarray]:
    """Validation predictions from pre-encoded ``(train, validation)`` matrices per fold.

    The counterpart of :func:`fold_predictions` for encoders that are expensive to refit (text
    or image ridges): the matrices are built once per fold and reused for every learner seed.
    LightGBM folds train side by side with at most ``MAX_THREADS_PER_FOLD`` threads each.

    Args:
        factory: Builds an unfitted model that takes the encoded matrices.
        mats: ``(train, validation)`` model matrices, one pair per fold.
        y: Target as an array (positions as in ``folds``).
        folds: Positional ``(train, val)`` index pairs.

    Returns:
        One prediction array per fold, in fold order.

    Raises:
        ValueError: If ``mats`` and ``folds`` differ in length.
    """
    if len(mats) != len(folds):
        raise ValueError(f"{len(mats)} matrix pairs for {len(folds)} folds")
    threads = max(1, min(MAX_THREADS_PER_FOLD, (os.cpu_count() or 1) // max(len(folds), 1)))
    use_threads = len(folds) > 1 and _lgbm_step(factory()) is not None

    def run(k: int) -> np.ndarray:
        model = factory()
        if use_threads:
            _lgbm_step(model).set_params(n_jobs=threads)
        X_tr, X_va = mats[k]
        model.fit(X_tr, y[folds[k][0]])
        return np.asarray(model.predict(X_va))

    if not use_threads:
        return [run(k) for k in range(len(folds))]
    return Parallel(n_jobs=len(folds), backend="threading")(
        delayed(run)(k) for k in range(len(folds))
    )


def extend_frozen_split(
    frozen: pd.Series, df: pd.DataFrame, listing_objects: pd.Series
) -> pd.Series:
    """Carry a frozen train/calib/test split over to changed data (new or re-linked objects).

    An object takes the side of its frozen listings, ``test`` before ``calib`` before ``train``,
    so a test object never moves into training when the linking merges it with other listings.
    Objects without a frozen listing (e.g. recovered by the data-quality pass) are training
    objects, so the hold-out set stays the same.

    Args:
        frozen: Split label per listing id of the frozen data.
        df: Objects of the new data (index = representative listing id, ``object_id``).
        listing_objects: ``object_id`` per listing id of the new data (all member listings).

    Returns:
        The split label per row of ``df``.
    """
    rank = {"test": 0, "calib": 1, "train": 2}
    member = listing_objects.reindex(frozen.index).dropna()
    side = frozen[member.index].map(rank).groupby(member.to_numpy()).min()
    label = df["object_id"].map(side).fillna(rank["train"]).astype(int)
    names = {v: k for k, v in rank.items()}
    return label.map(names).rename("split")
