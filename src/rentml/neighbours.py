"""Local price level from neighbouring listings as a feature block.

The rent and purchase-price models see the coordinates of an object and the target-encoded canton,
district and municipality, but not what comparable objects close by cost. Within a large
municipality such as Zurich or Geneva the price level varies more than between many
municipalities, and tree splits on coordinates only approximate it. :class:`NeighbourPrice` adds
the median log price per m² of the k nearest listings (LV95 distance) for several k, and the log
distance to the k-th neighbour, which tells the trees how local the level is.

Two sources of neighbours:

- **Own market** (``reference=None``): the training rows. ``fit_transform`` cross-fits over grouped
  folds, so no training row sees its own price; ``transform`` uses all training rows for new
  objects (validation and test rows, the app).
- **Other market** (``reference`` given): a fixed table of listings of the other market, e.g. the
  purchase prices around a rented flat. It holds no label of the model and is used as it is.

Rows with the same ``group_col`` value are never neighbours of each other: with the photo groups of
:mod:`rentml.images`, a flat listed twice cannot pass on its own price. Before the neighbours are
taken, the log price per m² can be adjusted to a common size and type by a linear fit on
``adjust_cols`` (fitted on the neighbour rows), so that the level reflects the location rather than
the mix of small and large flats nearby.
"""

import warnings
from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from rentml.config import RANDOM_STATE
from rentml.models import make_lgbm, monotone_vector
from rentml.text_model import TextFeatures, text_feature_names

COORD_COLS = ("east", "north")  # LV95 metres
PRICE_COL = "price"
CHUNK = 4096  # query rows per KD-tree call; bounds the (rows x neighbours) arrays


class NeighbourPrice(BaseEstimator, TransformerMixin):
    """Median log price per m² of the k nearest listings, plus the log distance to the k-th.

    Args:
        prefix: Start of the output column names, e.g. ``"knn_rent"``.
        reference: Listings of the other market with ``east``, ``north``, ``area_col``,
            ``price`` and, if used, ``group_col`` and ``adjust_cols``; ``None`` takes the
            neighbours from the training rows (own market).
        ks: Neighbour counts; one median column per k. The distance column belongs to the
            smallest k.
        area_col: Living area in m², turns the log price into a log price per m².
        group_col: Rows sharing a value are never neighbours of each other; ``None`` disables
            the exclusion.
        adjust_cols: Numeric columns of a linear adjustment of the log price per m² (e.g. log
            area, a house flag); empty keeps the raw price per m².
        n_folds: Grouped folds of the own-market cross-fitting.
        random_state: Seed of the fold shuffling.
    """

    def __init__(
        self,
        prefix: str = "knn",
        reference: pd.DataFrame | None = None,
        ks: Sequence[int] = (10, 50),
        area_col: str = "area",
        group_col: str | None = None,
        adjust_cols: Sequence[str] = (),
        n_folds: int = 5,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.prefix = prefix
        self.reference = reference
        self.ks = ks
        self.area_col = area_col
        self.group_col = group_col
        self.adjust_cols = adjust_cols
        self.n_folds = n_folds
        self.random_state = random_state

    def input_columns(self) -> list[str]:
        """Columns the block reads from the model frame.

        Returns:
            Coordinates, plus area and adjustment columns for the own market, plus the group
            column if set.
        """
        cols = [*COORD_COLS]
        if self.reference is None:
            cols += [self.area_col, *self.adjust_cols]
        if self.group_col:
            cols.append(self.group_col)
        return list(dict.fromkeys(cols))

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Output column names: ``<prefix>_k<k>`` per k and ``<prefix>_logdist<min k>``."""
        ks = sorted(self.ks)
        names = [f"{self.prefix}_k{k}" for k in ks] + [f"{self.prefix}_logdist{ks[0]}"]
        return np.asarray(names, dtype=object)

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> Self:
        """Store the neighbour listings (training rows or ``reference``) and the adjustment.

        Args:
            X: Model frame with the columns of :meth:`input_columns`.
            y: Log prices of the rows of ``X``; required for the own market.

        Returns:
            The fitted block.

        Raises:
            ValueError: Without ``y`` for the own market, or if no listing can be a neighbour.
        """
        frame, log_price = self._source(X, y)
        rate = self._log_rate(frame, log_price)
        self._fit_adjustment(frame, rate)
        value = self._adjust(frame, rate)
        xy = frame[list(COORD_COLS)].to_numpy(float)
        ok = np.isfinite(xy).all(axis=1) & np.isfinite(value)
        if not ok.any():
            raise ValueError("No neighbour listing with coordinates, area and price")
        self.value_ = value[ok]
        self.groups_ = frame[self.group_col].to_numpy()[ok] if self.group_col else None
        self.tree_ = KDTree(xy[ok])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Neighbour features of new rows, from all stored neighbour listings."""
        feats = _knn_features(self.tree_, self.value_, self.groups_, *self._query(X), self.ks)
        return pd.DataFrame(feats, index=X.index, columns=self.get_feature_names_out())

    def fit_transform(
        self, X: pd.DataFrame, y: np.ndarray | None = None, **fit_params: object
    ) -> pd.DataFrame:
        """Fit, then return the training features, cross-fitted for the own market.

        For the own market, every row takes its neighbours from the other grouped folds only, so
        neither its own price nor that of its group enters its features.
        """
        self.fit(X, y)
        if self.reference is not None:
            return self.transform(X)
        xy, groups = self._query(X)
        value = self._adjust(X, self._log_rate(X, np.asarray(y, float)))
        usable = np.isfinite(xy).all(axis=1) & np.isfinite(value)
        fold_groups = groups if groups is not None else np.arange(len(X))
        n_splits = min(self.n_folds, len(pd.unique(fold_groups)))
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        out = np.full((len(X), len(self.ks) + 1), np.nan)
        for tr, va in splitter.split(xy, groups=fold_groups):
            ref = tr[usable[tr]]
            if len(ref):
                ref_groups = groups[ref] if groups is not None else None
                va_groups = groups[va] if groups is not None else None
                out[va] = _knn_features(KDTree(xy[ref]), value[ref], ref_groups, xy[va],
                                        va_groups, self.ks)  # fmt: skip
        return pd.DataFrame(out, index=X.index, columns=self.get_feature_names_out())

    def _source(self, X: pd.DataFrame, y: np.ndarray | None) -> tuple[pd.DataFrame, np.ndarray]:
        if self.reference is not None:
            return self.reference, np.log(self.reference[PRICE_COL].to_numpy(float))
        if y is None:
            raise ValueError("The own-market block needs the log prices y")
        return X, np.asarray(y, float)

    def _query(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        groups = X[self.group_col].to_numpy() if self.group_col else None
        return X[list(COORD_COLS)].to_numpy(float), groups

    def _log_rate(self, frame: pd.DataFrame, log_price: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.asarray(log_price, float) - np.log(frame[self.area_col].to_numpy(float))
        return np.where(np.isfinite(rate), rate, np.nan)

    def _fit_adjustment(self, frame: pd.DataFrame, rate: np.ndarray) -> None:
        self.adjust_mean_: np.ndarray | None = None
        self.adjust_coef_: np.ndarray | None = None
        if not self.adjust_cols:
            return
        A = frame[list(self.adjust_cols)].to_numpy(float)
        ok = np.isfinite(rate) & np.isfinite(A).all(axis=1)
        if ok.sum() <= A.shape[1]:
            raise ValueError("Too few complete rows for the price adjustment")
        mean = A[ok].mean(axis=0)
        design = np.column_stack([np.ones(int(ok.sum())), A[ok] - mean])
        self.adjust_mean_ = mean
        self.adjust_coef_ = np.linalg.lstsq(design, rate[ok], rcond=None)[0][1:]

    def _adjust(self, frame: pd.DataFrame, rate: np.ndarray) -> np.ndarray:
        if self.adjust_coef_ is None:
            return rate
        A = frame[list(self.adjust_cols)].to_numpy(float)
        shift = (A - self.adjust_mean_) @ self.adjust_coef_
        return np.where(np.isfinite(shift), rate - shift, rate)  # incomplete rows stay raw


def _knn_features(
    tree: KDTree,
    value: np.ndarray,
    ref_groups: np.ndarray | None,
    xy: np.ndarray,
    groups: np.ndarray | None,
    ks: Sequence[int],
) -> np.ndarray:
    ks = sorted(ks)
    out = np.full((len(xy), len(ks) + 1), np.nan)
    finite = np.flatnonzero(np.isfinite(xy).all(axis=1))
    exclude = ref_groups is not None and groups is not None
    counts = pd.Series(ref_groups).value_counts() if exclude else None
    for start in range(0, len(finite), CHUNK):
        rows = finite[start : start + CHUNK]
        # query enough neighbours that k remain after dropping the row's own group
        buffer = int(pd.Series(groups[rows]).map(counts).fillna(0).max()) if exclude else 0
        k = min(ks[-1] + buffer, tree.n)
        dist, idx = tree.query(xy[rows], k=k)
        dist, idx = dist.reshape(len(rows), -1), idx.reshape(len(rows), -1)
        valid = idx < tree.n
        idx = np.minimum(idx, tree.n - 1)
        if exclude:
            valid &= ref_groups[idx] != groups[rows][:, None]
        rank = np.cumsum(valid, axis=1)
        with warnings.catch_warnings():  # rows without any valid neighbour stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            for j, kk in enumerate(ks):
                out[rows, j] = np.nanmedian(np.where(valid & (rank <= kk), value[idx], np.nan), 1)
            at_k = np.where(valid & (rank == ks[0]), dist, np.nan)
            out[rows, -1] = np.log1p(np.nanmax(at_k, axis=1))
    return out


def make_neighbour_te_lgbm(
    features: Sequence[str],
    te_cols: Sequence[str],
    blocks: Sequence[NeighbourPrice],
    params: dict[str, object] | None = None,
    monotone_increasing: Sequence[str] = (),
    text_features: TextFeatures | None = None,
) -> Pipeline:
    """LightGBM-TE (:func:`rentml.models.make_te_lgbm`) plus neighbour blocks, optionally text.

    The model matrix has the encoded ``te_cols``, the text columns (with ``text_features``), the
    columns of each block, then ``features``; ``pipe[:-1]`` builds it for new rows. Group columns
    are read by the blocks only and never reach the trees.

    Args:
        features: Passthrough model columns.
        te_cols: Location keys for the target encoder.
        blocks: Neighbour blocks with distinct prefixes.
        params: LightGBM parameters.
        monotone_increasing: Columns with an increasing monotone constraint.
        text_features: Optional text block (:class:`rentml.text_model.TextFeatures`).

    Returns:
        Unfitted pipeline with the steps ``encode`` and ``model``.

    Raises:
        ValueError: If two blocks share a prefix.
    """
    prefixes = [block.prefix for block in blocks]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"Neighbour blocks need distinct prefixes, got {prefixes}")
    te = TargetEncoder(target_type="continuous", random_state=RANDOM_STATE)
    steps: list[tuple] = [("te", te, list(te_cols))]
    columns = [*te_cols]
    if text_features is not None:
        steps.append(("text", text_features, [text_features.text_col, text_features.area_col]))
        columns += text_feature_names(text_features.n_svd, text_features.ridge)
    for block in blocks:
        steps.append((block.prefix, block, block.input_columns()))
        columns += list(block.get_feature_names_out())
    steps.append(("num", "passthrough", list(features)))
    columns += [*features]
    encode = ColumnTransformer(steps, verbose_feature_names_out=False)
    monotone = monotone_vector(columns, monotone_increasing) if monotone_increasing else None
    return Pipeline([("encode", encode.set_output(transform="pandas")),
                     ("model", make_lgbm(params, monotone))])  # fmt: skip
