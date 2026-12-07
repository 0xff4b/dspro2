"""Tests for rentml.text_model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from rentml.intervals import RentModelBundle
from rentml.text_model import (
    TEXT_COL,
    TEXT_RATE,
    TextFeatures,
    cv_predict_encoded,
    driver_label,
    encode_folds,
    make_text_te_lgbm,
    select_bundle,
    text_feature_names,
    tune_lgbm_encoded,
    usable_text,
    with_description,
)

GROUP_COLS = ["re_canton", "re_district", "re_municipality"]
FILLER = "Helle Wohnung an ruhiger Lage, Küche mit Geschirrspüler, Keller und Estrich, "


def _listings(n: int = 400, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Synthetic flats whose rent per m² is 25 % higher when the text mentions a lake view."""
    rng = np.random.default_rng(seed)
    canton = rng.integers(0, 3, n)
    area = rng.uniform(30, 150, n)
    lake = rng.random(n) < 0.4
    words = np.where(lake, "mit traumhafter Seesicht und Balkon.", "mit Blick in den Hof.")
    desc = pd.Series([FILLER + w for w in words], dtype="string")
    desc[::25] = "kurz"  # unusable: shorter than MIN_TEXT_CHARS
    frame = pd.DataFrame(
        {
            "re_canton": [f"K{c}" for c in canton],
            "re_district": [f"K{c}/0" for c in canton],
            "re_municipality": [
                f"K{c}/0/{m}" for c, m in zip(canton, rng.integers(0, 3, n), strict=True)
            ],
            "area": area,
            "rooms": np.round(area / 30).clip(1),
            TEXT_COL: desc.to_numpy(),
        }
    )
    y_log = 3.0 + np.log(area) + 0.2 * canton + 0.25 * lake + rng.normal(0, 0.05, n)
    return frame, y_log


@pytest.fixture(scope="module")
def flats() -> tuple[pd.DataFrame, np.ndarray]:
    return _listings()


def test_usable_text_needs_min_chars_and_handles_missing() -> None:
    texts = pd.Series([FILLER, "kurz", None, "   " + "x" * 10 + "   "])
    assert usable_text(texts).tolist() == [True, False, False, False]


def test_text_features_columns_oof_and_short_texts(flats) -> None:
    X, y = flats
    tf = TextFeatures(n_svd=5)
    train_out = tf.fit_transform(X, y)
    assert list(train_out.columns) == text_feature_names(5) == list(tf.get_feature_names_out())
    short = ~usable_text(X[TEXT_COL])
    assert train_out.loc[short, "tfidf_0"].isna().all()
    assert train_out.loc[short, TEXT_RATE].isna().all()
    assert (train_out.loc[short, "kw_lake_view"] == 0).all()
    # the training column is cross-fitted, so it differs from the full-data ridge
    full = tf.transform(X)
    assert not np.allclose(train_out.loc[~short, TEXT_RATE], full.loc[~short, TEXT_RATE])
    lake = X[TEXT_COL].str.contains("Seesicht").to_numpy() & ~short
    gap = train_out.loc[lake, TEXT_RATE].mean() - train_out.loc[~lake & ~short, TEXT_RATE].mean()
    assert 0.1 < gap < 0.4  # the ridge recovers most of the 0.25 log premium


def test_text_features_without_ridge_and_without_texts(flats) -> None:
    X, y = flats
    out = TextFeatures(n_svd=4, ridge=False).fit_transform(X, y)
    assert TEXT_RATE not in out and out.shape[1] == len(text_feature_names(4, ridge=False))
    with pytest.raises(ValueError, match="No description"):
        TextFeatures().fit(X.assign(**{TEXT_COL: "kurz"}), y)


def test_text_te_lgbm_beats_no_text_and_is_monotone(flats) -> None:
    X, y = flats
    params = {"n_estimators": 150, "learning_rate": 0.05, "min_child_samples": 10}
    pipe = make_text_te_lgbm(["area", "rooms"], GROUP_COLS, params, ("area",),
                             TextFeatures(n_svd=5))  # fmt: skip
    pipe.fit(X.iloc[:300], y[:300])
    test = X.iloc[300:]
    err_text = np.abs(pipe.predict(test) - y[300:]).mean()
    no_text = test.assign(**{TEXT_COL: ""})
    err_none = np.abs(pipe.predict(no_text) - y[300:]).mean()
    assert err_text < err_none
    bigger = pipe.predict(test.assign(area=test["area"] + 20))
    assert (bigger >= pipe.predict(test) - 1e-12).all()


def _stub_bundle(name: str) -> RentModelBundle:
    return RentModelBundle(None, None, None, None, np.array([]), {"version": name})


def test_select_bundle_routes_on_usable_text() -> None:
    base = _stub_bundle("s0")
    base.text_variant = _stub_bundle("text")
    with_text = pd.DataFrame({TEXT_COL: [FILLER]})
    assert select_bundle(base, with_text).metadata["version"] == "text"
    assert select_bundle(base, pd.DataFrame({TEXT_COL: ["kurz"]})) is base
    assert select_bundle(base, pd.DataFrame({"area": [70.0]})) is base
    old = _stub_bundle("old")
    del old.text_variant  # bundles pickled before the field existed fall back to the class
    assert select_bundle(old, with_text) is old


def test_select_bundle_ladder_uses_details_and_photos() -> None:
    base = _stub_bundle("s0")
    base.text_variant = _stub_bundle("text")
    base.portal_variant = _stub_bundle("portal")
    base.text_portal_variant = _stub_bundle("text+portal")
    base.photo_variant = _stub_bundle("photos")
    assert select_bundle(base, pd.DataFrame({TEXT_COL: [FILLER]})).metadata["version"] == "text"
    details = pd.DataFrame({TEXT_COL: ["kurz"], "floor": [2.0]})
    assert select_bundle(base, details).metadata["version"] == "portal"
    both = pd.DataFrame({TEXT_COL: [FILLER], "has_lift": [1.0], "floor": [np.nan]})
    assert select_bundle(base, both).metadata["version"] == "text+portal"
    photo = pd.DataFrame({TEXT_COL: [FILLER], "has_lift": [1.0], "n_images": [2.0]})
    assert select_bundle(base, photo).metadata["version"] == "photos"
    vectors = pd.DataFrame({TEXT_COL: [FILLER], "clipv_0": [0.5]})
    assert select_bundle(base, vectors).metadata["version"] == "photos"
    assert select_bundle(base, pd.DataFrame({"area": [70.0]})) is base


def test_select_bundle_skips_variants_that_were_not_trained() -> None:
    base = _stub_bundle("s0")
    base.portal_variant = _stub_bundle("portal")
    both = pd.DataFrame({TEXT_COL: [FILLER], "has_lift": [1.0]})
    # no text variant in this run: the details still count, the text is ignored
    assert select_bundle(base, both).metadata["version"] == "portal"


def test_encode_folds_and_tune_on_fixed_matrices(flats) -> None:
    X, y = flats
    folds = list(KFold(3, shuffle=True, random_state=0).split(X))
    encoder = make_text_te_lgbm(["area"], GROUP_COLS, text_features=TextFeatures(n_svd=3))[:-1]
    mats = encode_folds(encoder, X, y, folds)
    assert len(mats) == 3 and all(
        len(va) == len(f[1]) for (_, va), f in zip(mats, folds, strict=True)
    )
    fast = {"n_estimators": 60, "learning_rate": 0.1}
    oof = cv_predict_encoded(mats, y, folds, fast)
    assert np.isfinite(oof).all()
    start = fast | {
        "num_leaves": 15,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.01,
    }
    best, study = tune_lgbm_encoded(mats, y, folds, n_trials=2, start=start)
    assert len(study.trials) == 2 and study.trials[0].params["num_leaves"] == 15
    assert set(best) == set(start)


def test_with_description_anonymises_and_labels() -> None:
    row = pd.DataFrame({"area": [70.0]})
    base = _stub_bundle("s0")
    base.text_variant = _stub_bundle("text")
    out, chosen = with_description(base, row, FILLER + "Miete CHF 2'150.-, Tel. 079 123 45 67")
    assert "2'150" not in out[TEXT_COL].iloc[0] and "079" not in out[TEXT_COL].iloc[0]
    assert chosen is base.text_variant
    out, chosen = with_description(base, row, None)
    assert out[TEXT_COL].iloc[0] == "" and chosen is base
    assert driver_label(TEXT_RATE) == "Inseratetext (Gesamteindruck)"
    assert driver_label("kw_lake_view") == "Inseratetext: lake view"
    assert driver_label("area") is None
