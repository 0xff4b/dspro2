"""Tests for rentml.images (synthetic manifests and vectors, no photos)."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rentml.images import (
    GROUP_COL,
    IMG_RATE,
    ImageFeatures,
    add_photo_block,
    choose_alpha,
    image_feature_names,
    listing_vectors,
    load_manifest,
    make_image_te_lgbm,
    max_similarity,
    near_duplicate_files,
    photo_groups,
    photo_groups_for,
    shares_photo,
    vector_frame,
    zero_shot_probs,
)

GROUP_COLS = ["re_canton", "re_district", "re_municipality"]


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture
def store() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Three listings: 1 has two photos, 2 shares photo ``b`` with 1, 3 has a broken file."""
    manifest = pd.DataFrame({
        "listing_id": [1, 1, 2, 2, 3],
        "position": [2, 1, 1, 2, 1],
        "sha256": ["a", "b", "b", "c", "d"],
    })  # fmt: skip
    files = pd.DataFrame({"sha256": ["a", "b", "c", "d"], "ok": [True, True, True, False]})
    vectors = _unit(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]) + 1e-12)
    return manifest, files, vectors


def test_load_manifest_casts_ids_and_drops_placeholders(tmp_path: Path) -> None:
    db = tmp_path / "images.db"
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE listing_images (listing_id TEXT, position INTEGER, path TEXT, "
            "content_type TEXT, bytes INTEGER, sha256 TEXT)"
        )
        con.executemany(
            "INSERT INTO listing_images VALUES (?, ?, ?, ?, ?, ?)",
            [("42", 2, "p/42/02.jpg", "image/jpeg", 30_000, "x"),
             ("42", 1, "p/42/01.jpg", "image/jpeg", 500, "y"),
             ("7", 1, None, None, None, None)],
        )  # fmt: skip
    manifest = load_manifest(db)
    assert manifest["listing_id"].dtype == np.int64
    assert manifest[["listing_id", "position"]].values.tolist() == [[42, 2]]


def test_load_manifest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.db")


def test_listing_vectors_mean_cover_and_missing(store: tuple) -> None:
    manifest, files, vectors = store
    mean, counts = listing_vectors(manifest, files, vectors, [3, 1, 99])
    assert counts.tolist() == [0, 2, 0]  # the broken file of listing 3 is not usable
    assert np.isnan(mean[[0, 2]]).all()
    np.testing.assert_allclose(mean[1], _unit(np.array([[1.0, 1.0]]))[0], atol=1e-6)
    cover, _ = listing_vectors(manifest, files, vectors, [1], how="cover")
    np.testing.assert_allclose(cover[0], vectors[1], atol=1e-6)  # position 1 is file "b"


def test_listing_vectors_rejects_bad_arguments(store: tuple) -> None:
    manifest, files, vectors = store
    with pytest.raises(ValueError, match="how"):
        listing_vectors(manifest, files, vectors, [1], how="median")
    with pytest.raises(ValueError, match="unique"):
        listing_vectors(manifest, files, vectors, [1, 1])


def test_photo_groups_link_listings_sharing_a_file(store: tuple) -> None:
    manifest, _, _ = store
    groups = photo_groups(manifest, [1, 2, 3, 4])
    assert groups[0] == groups[1]
    assert len({groups[0], groups[2], groups[3]}) == 3


def test_near_duplicate_files_link_groups(store: tuple) -> None:
    manifest, files, vectors = store
    links = near_duplicate_files(files, vectors, ["a", "c", "b", "a"], threshold=0.7)
    pairs = {frozenset(p) for p in links[["sha_a", "sha_b"]].itertuples(index=False)}
    assert pairs == {frozenset({"a", "c"}), frozenset({"b", "c"})}  # cos 0.71, a-b is 0
    assert (links["cosine"] >= 0.7).all()
    manifest = pd.concat([manifest, pd.DataFrame({"listing_id": [4], "position": [1],
                                                  "sha256": ["c"]})])  # fmt: skip
    plain = photo_groups(manifest, [1, 3, 4])
    linked = photo_groups(manifest, [1, 3, 4], links)
    assert plain[0] != plain[2] and linked[0] == linked[2] and linked[1] != linked[0]


def test_near_duplicate_files_unknown_sha_raises(store: tuple) -> None:
    _, files, vectors = store
    with pytest.raises(KeyError):
        near_duplicate_files(files, vectors, ["a", "zz"], threshold=0.9)


def test_shares_photo_and_max_similarity(store: tuple) -> None:
    manifest, files, vectors = store
    assert shares_photo(manifest, [2, 3, 5], [1]).tolist() == [True, False, False]
    sim = max_similarity(manifest, files, vectors, [2, 3], [1])
    assert sim.loc[2] == pytest.approx(1.0, abs=1e-6)  # file "b" also belongs to listing 1
    assert np.isnan(sim.loc[3])


def test_zero_shot_probs_rows_sum_to_one() -> None:
    probs = zero_shot_probs(np.eye(2), np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert probs.argmax(axis=1).tolist() == [0, 1]


def _flats(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Flats whose rent per m² rises along one direction of an 8-dim photo vector."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(30, 150, n)
    quality = rng.normal(0, 1, n)
    vec = _unit(rng.normal(0, 1, (n, 8)) * 0.3 + np.outer(quality, np.eye(8)[0]))
    vec[::10] = np.nan  # no photo
    frame = vector_frame(vec, pd.RangeIndex(n))
    canton = rng.integers(0, 3, n)
    frame = frame.assign(
        area=area, rooms=np.round(area / 30).clip(1), re_canton=[f"K{c}" for c in canton],
        re_district=[f"K{c}/0" for c in canton], re_municipality=[f"K{c}/0/0" for c in canton],
        **{GROUP_COL: np.arange(n) // 2},  # pairs share a photo
    )  # fmt: skip
    y_log = 3.0 + np.log(area) + 0.1 * canton + 0.2 * quality + rng.normal(0, 0.05, n)
    return frame, y_log, [c for c in frame if c.startswith("imgv_")]


def test_image_features_oof_rate_and_missing_rows() -> None:
    frame, y_log, cols = _flats()
    frame = frame[[*cols, "area", GROUP_COL]]  # the columns the pipeline passes to the block
    feats = ImageFeatures(n_pca=3, alphas=(0.1, 10.0, 1000.0))
    out = feats.fit_transform(frame, y_log)
    assert list(out.columns) == image_feature_names(3)
    assert out.loc[::10].isna().all().all()
    has = ~np.isnan(out[IMG_RATE].to_numpy())
    rate = y_log - np.log(frame["area"].to_numpy())
    assert np.corrcoef(out[IMG_RATE][has], rate[has])[0, 1] > 0.6
    new = feats.transform(frame)
    assert not np.allclose(new[IMG_RATE][has], out[IMG_RATE][has])  # in-sample vs cross-fitted


def test_image_features_without_any_photo_raises() -> None:
    frame, y_log, cols = _flats(20)
    frame[cols] = np.nan
    with pytest.raises(ValueError, match="photo"):
        ImageFeatures(n_pca=2).fit(frame[[*cols, "area", GROUP_COL]], y_log)


def test_choose_alpha_prefers_weak_penalty_for_clean_signal() -> None:
    rng = np.random.default_rng(1)
    V = rng.normal(size=(300, 5))
    rate = V @ np.array([1.0, -1.0, 0.5, 0.0, 0.0]) + rng.normal(0, 0.01, 300)
    assert choose_alpha(V, rate, np.arange(300), (0.1, 1000.0)) == pytest.approx(0.1)


def test_make_image_te_lgbm_fits_and_predicts() -> None:
    frame, y_log, cols = _flats()
    pipe = make_image_te_lgbm(
        ["area", "rooms"], GROUP_COLS, cols, {"n_estimators": 30, "verbose": -1},
        monotone_increasing=("area",), image_features=ImageFeatures(n_pca=2, alphas=(1.0,)),
    )  # fmt: skip
    pipe.fit(frame, y_log)
    matrix = pipe[:-1].transform(frame)
    assert list(matrix.columns) == [*GROUP_COLS, IMG_RATE, "img_pc_0", "img_pc_1", "area", "rooms"]
    assert GROUP_COL not in matrix
    assert np.isfinite(pipe.predict(frame)).all()


def test_make_image_te_lgbm_extra_block_gets_its_own_prefix() -> None:
    frame, y_log, cols = _flats()
    aer_cols = [c.replace("imgv_", "aerv_") for c in cols]
    frame = frame.join(frame[cols].set_axis(aer_cols, axis=1).iloc[::-1].set_index(frame.index))
    frame["aer_group"] = np.arange(len(frame))
    aer = ImageFeatures(group_col="aer_group", n_pca=1, alphas=(1.0,), prefix="aer")
    pipe = make_image_te_lgbm(
        ["area"], GROUP_COLS, cols, {"n_estimators": 20, "verbose": -1},
        image_features=ImageFeatures(n_pca=1, alphas=(1.0,)), extra_blocks=[(aer, aer_cols)],
    )  # fmt: skip
    pipe.fit(frame, y_log)
    matrix = pipe[:-1].transform(frame)
    assert list(matrix.columns) == [*GROUP_COLS, IMG_RATE, "img_pc_0", "aer_rate", "aer_pc_0",
                                    "area"]  # fmt: skip
    assert not np.allclose(matrix[IMG_RATE].fillna(0), matrix["aer_rate"].fillna(0))
    assert image_feature_names(2, prefix="aer") == ["aer_rate", "aer_pc_0", "aer_pc_1"]


def test_photo_groups_for_skips_files_without_a_vector() -> None:
    manifest = pd.DataFrame({"listing_id": [1, 2], "position": [0, 0], "sha256": ["a", "missing"]})
    files = pd.DataFrame({"sha256": ["a"], "ok": [True]})
    groups = photo_groups_for([1, 2], manifest, files, np.ones((1, 2), dtype=np.float32))
    assert len(groups) == 2 and groups[0] != groups[1]


def test_add_photo_block_joins_vectors_count_and_groups() -> None:
    manifest = pd.DataFrame(
        {"listing_id": [1, 1, 2], "position": [0, 1, 0], "sha256": ["a", "b", "a"]}
    )
    files = pd.DataFrame({"sha256": ["a", "b"], "ok": [True, True]})
    vectors = np.eye(2, dtype=np.float32)
    frame = pd.DataFrame({"area": [50.0, 60.0, 70.0]}, index=pd.Index([1, 2, 3]))
    out = add_photo_block(
        frame,
        manifest=manifest,
        files=files,
        vectors={"dino": vectors},
        backbones={"dino": "dinov2_s"},
    )
    assert out.loc[1, "n_images"] == 2 and out.loc[3, "n_images"] == 0
    assert out.loc[3, ["dinov_0", "dinov_1"]].isna().all()
    np.testing.assert_allclose(out.loc[2, ["dinov_0", "dinov_1"]], [1.0, 0.0])
    assert out.loc[1, GROUP_COL] == out.loc[2, GROUP_COL]  # shared photo file
    assert out.loc[3, GROUP_COL] != out.loc[1, GROUP_COL]
    pd.testing.assert_index_equal(out.index, frame.index)


def test_make_image_te_lgbm_rejects_duplicate_prefixes() -> None:
    _, _, cols = _flats(20)
    with pytest.raises(ValueError, match="distinct prefixes"):
        make_image_te_lgbm(["area"], GROUP_COLS, cols, extra_blocks=[(ImageFeatures(), cols)])
