"""Listing text as model input: keyword flags, TF-IDF-SVD and an out-of-fold text ridge.

The RQ1 ablation (stage S1) showed that the description lowers the test MAE significantly. This
module turns those text features into a scikit-learn transformer, so the fitted text steps travel
inside the app bundle's encoder (``RentModelBundle.text_variant``) instead of living only in the
notebook. Without a usable description the app falls back to the S0 bundle
(:func:`select_bundle`).
"""

from collections.abc import Sequence
from typing import Self

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from rentml import text
from rentml.config import RANDOM_STATE
from rentml.intervals import RentModelBundle
from rentml.models import Folds, make_lgbm, monotone_vector
from rentml.models import _suggest_lgbm_params as suggest_lgbm_params  # same search space

TEXT_COL = "description_anon"
MIN_TEXT_CHARS = 50  # shorter descriptions carry no usable signal (same rule as RQ1)
TEXT_RATE = "text_rate"


def usable_text(texts: pd.Series) -> np.ndarray:
    """True where a description has at least :data:`MIN_TEXT_CHARS` characters."""
    return texts.astype("string").fillna("").str.strip().str.len().ge(MIN_TEXT_CHARS).to_numpy()


def text_feature_names(n_svd: int = 50, ridge: bool = True) -> list[str]:
    """Output columns of :class:`TextFeatures`, in order (known before fitting)."""
    kw = [f"kw_{k}" for k in text.KEYWORD_PATTERNS]
    return kw + [f"tfidf_{i}" for i in range(n_svd)] + ([TEXT_RATE] if ridge else [])


class TextFeatures(BaseEstimator, TransformerMixin):
    """Keyword flags, TF-IDF-SVD components and an out-of-fold ridge on the full TF-IDF.

    The ridge predicts the log rent per m² from the sparse word and character n-grams of the
    description and enters the trees as one column (``text_rate``, a stacked text model).
    ``fit_transform`` cross-fits it, so a training row never sees its own rent; ``transform``
    uses the ridge fitted on all usable training texts. The vocabulary and the SVD are
    unsupervised and fitted once on all usable training texts. Rows without a usable text get
    keyword flags 0 and NaN for the SVD and ridge columns.

    Args:
        text_col: Column with the anonymised description.
        area_col: Living area (m²), turns the log rent into the log rent per m².
        n_svd: TF-IDF-SVD components.
        ridge: Add the out-of-fold ridge column.
        alpha: Ridge penalty.
        n_folds: Folds of the out-of-fold ridge.
        random_state: Seed of the SVD and the folds.
        n_jobs: Parallel ridge fits in ``fit_transform`` (joblib; the fold fits are independent).
    """

    def __init__(
        self,
        text_col: str = TEXT_COL,
        area_col: str = "area",
        n_svd: int = 50,
        ridge: bool = True,
        alpha: float = 3.0,
        n_folds: int = 5,
        random_state: int = RANDOM_STATE,
        n_jobs: int | None = -1,
    ) -> None:
        self.text_col = text_col
        self.area_col = area_col
        self.n_svd = n_svd
        self.ridge = ridge
        self.alpha = alpha
        self.n_folds = n_folds
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _texts(self, X: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        texts = X[self.text_col].astype("string").fillna("")
        return texts.tolist(), usable_text(texts)

    def _rate(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, float) - np.log(X[self.area_col].to_numpy(float))

    def _fit_lsa(self, X: pd.DataFrame) -> tuple[sparse.csr_matrix, np.ndarray]:
        docs, ok = self._texts(X)
        if not ok.any():
            raise ValueError(f"No description with at least {MIN_TEXT_CHARS} characters")
        used = [d for d, keep in zip(docs, ok, strict=True) if keep]
        self.lsa_ = text.make_tfidf_svd(self.n_svd).set_params(svd__random_state=self.random_state)
        self.lsa_.fit(used)
        return self._sparse(used), ok

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Fit vocabulary, SVD and ridge on the usable texts of ``X`` (``y``: log rent)."""
        tfidf, ok = self._fit_lsa(X)
        if self.ridge:
            self.ridge_, self.rate_mean_ = _fit_ridge(tfidf, self._rate(X, y)[ok], self.alpha)
        return self

    def _frame(self, X: pd.DataFrame, rate: np.ndarray | None) -> pd.DataFrame:
        docs, ok = self._texts(X)
        kw = text.keyword_flags(X[self.text_col]).astype(float)
        kw.loc[~ok] = 0.0
        svd = np.full((len(X), self.n_svd), np.nan)
        if ok.any():
            svd[ok] = self.lsa_.transform([d for d, keep in zip(docs, ok, strict=True) if keep])
        out = kw.join(pd.DataFrame(svd, index=X.index, columns=[f"tfidf_{i}" for i in range(
            self.n_svd)]))  # fmt: skip
        if self.ridge:
            if rate is None:
                rate = np.full(len(X), np.nan)
                if ok.any():
                    tfidf = self._sparse([d for d, keep in zip(docs, ok, strict=True) if keep])
                    rate[ok] = self.ridge_.predict(tfidf) + self.rate_mean_
            out[TEXT_RATE] = rate
        return out

    def _sparse(self, docs: list[str]) -> sparse.csr_matrix:
        return self.lsa_.named_steps["tfidf"].transform(docs)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Text features of new rows with the models fitted on all training texts."""
        return self._frame(X, None)

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Fit, then return training features with a cross-fitted ``text_rate`` column."""
        if not self.ridge:
            return self.fit(X, y)._frame(X, None)
        tfidf, ok = self._fit_lsa(X)
        rate = self._rate(X, y)[ok]
        folds = list(KFold(self.n_folds, shuffle=True, random_state=self.random_state).split(rate))
        # one job per fold plus the full fit served by transform(); results keep this order
        fits = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_ridge)(tfidf[rows], rate[rows], self.alpha)
            for rows in [np.arange(len(rate)), *(tr for tr, _ in folds)]
        )
        (self.ridge_, self.rate_mean_), fold_fits = fits[0], fits[1:]
        pos, oof = np.flatnonzero(ok), np.full(len(X), np.nan)
        for (_, va), (fold_ridge, mean) in zip(folds, fold_fits, strict=True):
            oof[pos[va]] = fold_ridge.predict(tfidf[va]) + mean
        return self._frame(X, oof)

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Output column names (see :func:`text_feature_names`)."""
        return np.asarray(text_feature_names(self.n_svd, self.ridge), dtype=object)


def _fit_ridge(X: sparse.csr_matrix, rate: np.ndarray, alpha: float) -> tuple[Ridge, float]:
    """Ridge on the centred log rent per m² (the mean is added back at prediction)."""
    mean = float(rate.mean())
    return Ridge(alpha=alpha).fit(X, rate - mean), mean


def make_text_te_lgbm(
    features: Sequence[str],
    te_cols: Sequence[str],
    params: dict[str, object] | None = None,
    monotone_increasing: Sequence[str] = (),
    text_features: TextFeatures | None = None,
) -> Pipeline:
    """:func:`rentml.models.make_te_lgbm` plus :class:`TextFeatures` from the description.

    The model matrix has the encoded ``te_cols``, then the text columns, then ``features``;
    ``pipe[:-1]`` builds it for new rows (the bundle's encoder).
    """
    text_step = text_features if text_features is not None else TextFeatures()
    encoder = TargetEncoder(target_type="continuous", random_state=RANDOM_STATE)
    encode = ColumnTransformer(
        [
            ("te", encoder, list(te_cols)),
            ("text", text_step, [text_step.text_col, text_step.area_col]),
            ("num", "passthrough", list(features)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    columns = [*te_cols, *text_feature_names(text_step.n_svd, text_step.ridge), *features]
    monotone = monotone_vector(columns, monotone_increasing) if monotone_increasing else None
    return Pipeline([("encode", encode), ("model", make_lgbm(params, monotone))])


# Structured listing fields the app can ask for (a subset of ``rentml.data.portal_features``;
# the model ignores columns it did not see in training, so the union over the variants is used).
PORTAL_COLS = (
    "floor", "balcony_count", "has_lift", "has_balconies", "has_terraces",
    "has_parking_indoor", "has_parking_outdoor", "has_garden", "has_fireplace", "has_cellar",
    "has_dishwasher", "has_washingmachine", "is_brightly", "is_quiet", "is_central", "is_sunny",
)  # fmt: skip
PHOTO_PREFIXES = ("clipv_", "dinov_")


def has_portal_details(raw_row: pd.DataFrame) -> bool:
    """True where at least one structured listing field is filled in."""
    cols = [c for c in PORTAL_COLS if c in raw_row]
    return bool(cols) and bool(raw_row[cols].notna().any().any())


def has_photo_features(raw_row: pd.DataFrame) -> bool:
    """True where the row carries photo vectors (or a positive photo count)."""
    counts = pd.to_numeric(raw_row.get("n_images"), errors="coerce")
    if counts is not None and bool((counts > 0).any()):
        return True
    return any(
        c.startswith(PHOTO_PREFIXES) and bool(raw_row[c].notna().any()) for c in raw_row.columns
    )


def select_bundle(bundle: RentModelBundle, raw_row: pd.DataFrame) -> RentModelBundle:
    """Best bundle for the inputs in ``raw_row``: photos > text+portal > text > portal > S0.

    Variants that were not trained in the run are skipped, so an app with a bundle from before
    the listing fields existed keeps serving the text or S0 model. The photo model is only
    served when photo vectors travel with the row (:func:`has_photo_features`).
    """
    variants = bundle.variants()
    if "photos" in variants and has_photo_features(raw_row):
        return variants["photos"]
    text_ok = TEXT_COL in raw_row and bool(usable_text(raw_row[TEXT_COL]).all())
    portal_ok = has_portal_details(raw_row)
    if text_ok and portal_ok and "text_portal" in variants:
        return variants["text_portal"]
    if text_ok and "text" in variants:
        return variants["text"]
    if portal_ok and "portal" in variants:
        return variants["portal"]
    return bundle


def with_description(
    bundle: RentModelBundle, row: pd.DataFrame, description: str | None
) -> tuple[pd.DataFrame, RentModelBundle]:
    """Add the anonymised description to an app row and pick the bundle that serves it.

    The training texts were anonymised before feature extraction (contact data and rent
    figures removed), so the app applies the same :func:`rentml.text.anonymize` step.
    """
    anon = text.anonymize(description) if description and description.strip() else ""
    out = row.assign(**{TEXT_COL: anon})
    return out, select_bundle(bundle, out)


def driver_label(feature: str) -> str | None:
    """German app label of a text feature (``None`` for other features)."""
    if feature == TEXT_RATE:
        return "Inseratetext (Gesamteindruck)"
    if feature.startswith("tfidf_"):
        return "Inseratetext (Wortwahl)"
    if feature.startswith("kw_"):
        return f"Inseratetext: {feature.removeprefix('kw_').replace('_', ' ')}"
    return None


EncodedFolds = list[tuple[pd.DataFrame, pd.DataFrame]]


def encode_folds(
    encoder: TransformerMixin, X: pd.DataFrame, y_log: np.ndarray, folds: Folds
) -> EncodedFolds:
    """(train, validation) model matrices per fold, each from a fresh clone of ``encoder``.

    The text ridge and the target encodings are refitted inside every fold, so the matrices
    can be reused for any number of LightGBM fits (tuning) without leaking the fold's rents.
    """
    out = []
    for train_idx, val_idx in folds:
        enc = clone(encoder)
        out.append((enc.fit_transform(X.iloc[train_idx], y_log[train_idx]),
                    enc.transform(X.iloc[val_idx])))  # fmt: skip
    return out


def cv_predict_encoded(
    mats: EncodedFolds, y_log: np.ndarray, folds: Folds, params: dict[str, object],
    monotone: list[int] | None = None,
) -> np.ndarray:  # fmt: skip
    """Out-of-fold rent predictions in CHF from :func:`encode_folds` matrices."""
    oof = np.full(len(y_log), np.nan)
    for (X_tr, X_va), (train_idx, val_idx) in zip(mats, folds, strict=True):
        model = make_lgbm(params, monotone).fit(X_tr, y_log[train_idx])
        oof[val_idx] = np.exp(model.predict(X_va))
    return oof


def tune_lgbm_encoded(
    mats: EncodedFolds, y_log: np.ndarray, folds: Folds, monotone: list[int] | None = None,
    n_trials: int = 30, start: dict[str, object] | None = None, seed: int = RANDOM_STATE,
) -> tuple[dict[str, object], optuna.Study]:  # fmt: skip
    """Seeded TPE on the CV MAE (CHF) over fixed fold matrices; ``start`` is tried first.

    Returns:
        The best parameters and the study.
    """
    y_chf = np.exp(np.asarray(y_log, float))

    def objective(trial: optuna.Trial) -> float:
        oof = cv_predict_encoded(mats, y_log, folds, suggest_lgbm_params(trial), monotone)
        return float(np.nanmean(np.abs(y_chf - oof)))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))  # fmt: skip
    if start:
        study.enqueue_trial(start)
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study
