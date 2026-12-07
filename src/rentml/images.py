"""Listing photos as model input: manifest, per-listing vectors and an out-of-fold image ridge.

The photos (``data/images_400``, Comparis CDN resizes 400 px wide) are copyrighted and stay
local, see ``docs/BILDATEN.md``. :mod:`rentml.image_embed` (PyTorch) turns every distinct file
into a frozen backbone vector; this module (NumPy and scikit-learn only) averages them per
listing and feeds them to LightGBM the way :mod:`rentml.text_model` feeds the description: an
out-of-fold ridge on the mean vector predicts the log rent per m² (``img_rate``) and a PCA
summarises the visual style (``img_pc_*``). Listings without a usable photo get NaN, which
LightGBM routes like any missing value.

Listings that share a photo file (a re-listed flat, one rendering for a whole new building) or a
near-duplicate of one (the same picture re-encoded by another portal) form one *photo group*: the
cross-fitting keeps a group in one fold, so a re-used photo cannot carry a rent into its own
out-of-fold estimate.
"""

import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from rentml.config import INTERIM, RANDOM_STATE
from rentml.models import make_lgbm, monotone_vector
from rentml.text_model import TextFeatures, text_feature_names

IMAGES_DB = INTERIM / "comparis_images.db"  # manifest of tools/download_images.py
STORE = INTERIM / "image_embeddings"  # files.parquet + <backbone>.npy from rentml.image_embed
LISTING_FILE = INTERIM / "image_embeddings.parquet"  # one mean vector per listing and backbone
MIN_BYTES = 2000  # smaller files are placeholders and icons (docs/BILDATEN.md)
VECTOR_PREFIX = "imgv_"
BACKBONES = {"clip": "clip_b32", "dino": "dinov2_s"}  # store names of rentml.image_embed
NEAR_DUPLICATE = 0.97  # DINOv2 cosine from which two files count as the same photo
IMG_RATE = "img_rate"
N_IMAGES = "n_images"
GROUP_COL = "img_group"
RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(0, 4, 9))


def load_manifest(path: Path = IMAGES_DB, min_bytes: int = MIN_BYTES) -> pd.DataFrame:
    """Downloaded photos (one row per listing and position) without placeholder files.

    ``listing_id`` is TEXT in the manifest and INTEGER in the cleaned tables; it is returned as
    ``int64`` so that joins with ``comparis_cleaned.db`` do not silently come back empty.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        df = pd.read_sql(
            "SELECT listing_id, position, path, content_type, bytes, sha256 FROM listing_images "
            "WHERE path IS NOT NULL AND sha256 IS NOT NULL",
            con,
        )
    finally:
        con.close()
    df["listing_id"] = df["listing_id"].astype("int64")
    df = df[df["bytes"] > min_bytes]
    return df.sort_values(["listing_id", "position"]).reset_index(drop=True)


def load_store(backbone: str, store: Path = STORE) -> tuple[pd.DataFrame, np.ndarray]:
    """Distinct photo files (``sha256``, ``path``, ``ok``) and their L2-normalised vectors."""
    files = pd.read_parquet(store / "files.parquet")
    vectors = np.load(store / f"{backbone}.npy", mmap_mode="r")
    if len(files) != len(vectors):
        raise ValueError(f"{backbone}: {len(vectors)} vectors for {len(files)} files")
    return files, vectors


def _usable(manifest: pd.DataFrame, files: pd.DataFrame, listing_ids: pd.Index) -> pd.DataFrame:
    ok = files.loc[files["ok"], "sha256"]
    keep = manifest["listing_id"].isin(listing_ids) & manifest["sha256"].isin(ok)
    return manifest.loc[keep, ["listing_id", "position", "sha256"]]


def listing_vectors(
    manifest: pd.DataFrame,
    files: pd.DataFrame,
    vectors: np.ndarray,
    listing_ids: Sequence[int],
    how: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """One renormalised photo vector per listing and the number of usable photos.

    Args:
        manifest: Output of :func:`load_manifest`.
        files: Distinct files of :func:`load_store` (row ``i`` belongs to ``vectors[i]``).
        vectors: L2-normalised file vectors.
        listing_ids: Listings in the order of the output rows (unique).
        how: ``mean`` of all photos or ``cover`` (the photo with the smallest position).

    Returns:
        A float32 matrix with NaN rows for listings without a usable photo, and the photo
        counts (0 for those listings).

    Raises:
        ValueError: If ``how`` is unknown or ``listing_ids`` repeats an id.
    """
    if how not in ("mean", "cover"):
        raise ValueError(f"how must be 'mean' or 'cover', not {how!r}")
    ids = pd.Index(listing_ids)
    if not ids.is_unique:
        raise ValueError("listing_ids must be unique")
    used = _usable(manifest, files, ids)
    counts = used.groupby("listing_id").size().reindex(ids, fill_value=0).to_numpy()
    if how == "cover":
        used = used.sort_values("position").drop_duplicates("listing_id")
    rows = pd.Index(files["sha256"]).get_indexer(used["sha256"])
    pos = ids.get_indexer(used["listing_id"])
    pick = sparse.csr_matrix((np.ones(len(used)), (pos, np.arange(len(used)))),
                             shape=(len(ids), len(used)))  # fmt: skip
    sums = np.asarray(pick @ np.asarray(vectors[rows], dtype=np.float32), dtype=np.float32)
    out = np.full_like(sums, np.nan)
    has = counts > 0
    out[has] = sums[has] / np.linalg.norm(sums[has], axis=1, keepdims=True)
    return out, counts


def vector_frame(matrix: np.ndarray, index: pd.Index, prefix: str = VECTOR_PREFIX) -> pd.DataFrame:
    """Photo vectors as ``<prefix>0 ... <prefix>{d-1}`` columns (input of the image block)."""
    cols = [f"{prefix}{i}" for i in range(matrix.shape[1])]
    return pd.DataFrame(matrix, index=index, columns=cols)


def near_duplicate_files(
    files: pd.DataFrame,
    vectors: np.ndarray,
    shas: Sequence[str],
    threshold: float,
    chunk: int = 512,
) -> pd.DataFrame:
    """Pairs of distinct files among ``shas`` whose vectors have a cosine of at least ``threshold``.

    Catches the same photo re-encoded (another format or size, hence another ``sha256``).

    Returns:
        Columns ``sha_a``, ``sha_b`` (each pair once) and ``cosine``.
    """
    uniq = pd.Index(pd.unique(np.asarray(shas, dtype=object)))
    rows = pd.Index(files["sha256"]).get_indexer(uniq)
    if (rows < 0).any():
        raise KeyError("shas without a vector in the store")
    vec = np.asarray(vectors[rows], dtype=np.float32)
    parts = []
    for start in range(0, len(vec), chunk):
        sim = vec[start : start + chunk] @ vec.T
        i, j = np.nonzero(sim >= threshold)
        keep = j > start + i  # upper triangle: each pair once, no self pairs
        parts.append((start + i[keep], j[keep], sim[i[keep], j[keep]]))
    a, b, cos = (np.concatenate(p) for p in zip(*parts, strict=True)) if parts else ([], [], [])
    return pd.DataFrame({"sha_a": uniq[a], "sha_b": uniq[b], "cosine": cos})


def photo_groups(
    manifest: pd.DataFrame, listing_ids: Sequence[int], file_links: pd.DataFrame | None = None
) -> np.ndarray:
    """Connected components of listings that share a photo file or a near-duplicate of one.

    Args:
        manifest: Output of :func:`load_manifest`.
        listing_ids: Listings in the order of the output (unique).
        file_links: Optional file pairs (``sha_a``, ``sha_b``) that count as the same photo,
            e.g. from :func:`near_duplicate_files`.

    Returns:
        Integer group labels in listing order; a listing without a photo is its own group.
    """
    ids = pd.Index(listing_ids)
    part = manifest[manifest["listing_id"].isin(ids)]
    links = file_links if file_links is not None else pd.DataFrame(columns=["sha_a", "sha_b"])
    file_index = pd.Index(pd.unique(pd.concat([part["sha256"], links["sha_a"], links["sha_b"]])))
    n = len(ids)
    src = np.concatenate([ids.get_indexer(part["listing_id"]),
                          n + file_index.get_indexer(links["sha_a"])])  # fmt: skip
    dst = np.concatenate([n + file_index.get_indexer(part["sha256"]),
                          n + file_index.get_indexer(links["sha_b"])])  # fmt: skip
    size = n + len(file_index)
    graph = sparse.coo_matrix((np.ones(len(src)), (src, dst)), shape=(size, size))
    return connected_components(graph, directed=False)[1][:n]


def photo_groups_for(
    ids: Sequence[int],
    manifest: pd.DataFrame,
    files: pd.DataFrame,
    vectors: np.ndarray,
    threshold: float = NEAR_DUPLICATE,
) -> np.ndarray:
    """Photo groups of ``ids``, counting re-encoded copies (cosine >= ``threshold``) as shared.

    Files without a vector in the store (placeholders, failed downloads) are ignored; they still
    link listings through :func:`photo_groups` by their file name.
    """
    shas = manifest.loc[manifest["listing_id"].isin(pd.Index(ids)), "sha256"]
    known = shas[shas.isin(pd.Index(files["sha256"]))]
    links = near_duplicate_files(files, vectors, known, threshold) if len(known) else None
    return photo_groups(manifest, ids, links)


def add_photo_block(
    frame: pd.DataFrame,
    manifest: pd.DataFrame | None = None,
    files: pd.DataFrame | None = None,
    vectors: dict[str, np.ndarray] | None = None,
    backbones: dict[str, str] | None = None,
    threshold: float = NEAR_DUPLICATE,
) -> pd.DataFrame:
    """``frame`` plus the mean photo vectors, the photo count and the photo group per object.

    A thin wrapper around :func:`listing_vectors`, :func:`vector_frame` and
    :func:`photo_groups_for` so the rent pipeline needs one call: the frame is indexed by
    listing id (the object's representative listing), the returned frame adds
    ``<backbone>v_<i>`` vector columns, ``n_images`` and ``img_group`` (the column
    :class:`ImageFeatures` expects).

    Args:
        frame: Objects, indexed by listing id.
        manifest: Output of :func:`load_manifest` (loaded from disk when None).
        files: Distinct photo files (loaded from the first backbone's store when None).
        vectors: Backbone vectors keyed like ``backbones`` (loaded when None, needs the
            vector store on disk).
        backbones: Mapping of column prefix to store name (default :data:`BACKBONES`).
        threshold: Near-duplicate cosine for :func:`photo_groups_for`.

    Returns:
        A copy of ``frame`` with the photo columns; rows without a photo keep NaN for the
        vectors and count 0.
    """
    backbones = BACKBONES if backbones is None else backbones
    manifest = load_manifest() if manifest is None else manifest
    files = load_store(next(iter(backbones.values())))[0] if files is None else files
    vectors = (
        {name: load_store(name)[1] for name in backbones.values()} if vectors is None else vectors
    )
    parts, counts = [], None
    for key in backbones:
        matrix, counts = listing_vectors(manifest, files, vectors[key], frame.index)
        parts.append(vector_frame(matrix, frame.index, prefix=f"{key}v_"))
    out = frame.join(parts)
    out[N_IMAGES] = counts
    dino = vectors["dino"] if "dino" in vectors else next(iter(vectors.values()))
    out[GROUP_COL] = photo_groups_for(frame.index, manifest, files, dino, threshold)
    return out


def shares_photo(
    manifest: pd.DataFrame, query_ids: Sequence[int], reference_ids: Sequence[int]
) -> np.ndarray:
    """True where a query listing has a photo file that also belongs to a reference listing."""
    ref = set(manifest.loc[manifest["listing_id"].isin(reference_ids), "sha256"])
    hit = manifest.loc[manifest["listing_id"].isin(query_ids)]
    flag = hit.assign(shared=hit["sha256"].isin(ref)).groupby("listing_id")["shared"].any()
    return flag.reindex(pd.Index(query_ids), fill_value=False).to_numpy()


def max_similarity(
    manifest: pd.DataFrame,
    files: pd.DataFrame,
    vectors: np.ndarray,
    query_ids: Sequence[int],
    reference_ids: Sequence[int],
    chunk: int = 1024,
) -> pd.Series:
    """Highest cosine between any photo of a query listing and any photo of the references.

    A value near 1 means the same photo (also re-encoded copies with another ``sha256``),
    i.e. a near-duplicate of a reference listing. NaN for query listings without a photo.
    """
    query = _usable(manifest, files, pd.Index(query_ids))
    ref = _usable(manifest, files, pd.Index(reference_ids))
    sha_index = pd.Index(files["sha256"])
    ref_rows = np.unique(sha_index.get_indexer(ref["sha256"]))
    ref_vec = np.asarray(vectors[ref_rows], dtype=np.float32)
    q_rows = sha_index.get_indexer(query["sha256"])
    best = np.empty(len(q_rows), np.float32)
    for start in range(0, len(q_rows), chunk):
        block = np.asarray(vectors[q_rows[start : start + chunk]], dtype=np.float32)
        best[start : start + chunk] = (block @ ref_vec.T).max(axis=1)
    per_listing = pd.Series(best, index=query["listing_id"].to_numpy()).groupby(level=0).max()
    return per_listing.reindex(pd.Index(query_ids)).rename("max_cosine")


def zero_shot_probs(vectors: np.ndarray, prompts: np.ndarray, scale: float = 100.0) -> np.ndarray:
    """CLIP zero-shot class probabilities: softmax of the scaled cosine to each prompt vector."""
    logits = scale * np.asarray(vectors, np.float32) @ np.asarray(prompts, np.float32).T
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def image_feature_names(n_pca: int = 16, ridge: bool = True, prefix: str = "img") -> list[str]:
    """Output columns of :class:`ImageFeatures`, in order (known before fitting)."""
    return ([f"{prefix}_rate"] if ridge else []) + [f"{prefix}_pc_{i}" for i in range(n_pca)]


def _rate_ridge(alpha: float) -> Pipeline:
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _group_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, ...]]:
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(groups, groups=groups))


def choose_alpha(
    V: np.ndarray, rate: np.ndarray, groups: np.ndarray, alphas: Sequence[float],
    n_folds: int = 5, seed: int = RANDOM_STATE,
) -> float:  # fmt: skip
    """Ridge penalty with the lowest grouped-CV squared error of the log rent per m²."""
    folds = _group_folds(groups, n_folds, seed)
    errors = []
    for alpha in alphas:
        sse = 0.0
        for tr, va in folds:
            pred = _rate_ridge(alpha).fit(V[tr], rate[tr]).predict(V[va])
            sse += float(np.sum((rate[va] - pred) ** 2))
        errors.append(sse)
    return float(alphas[int(np.argmin(errors))])


class ImageFeatures(BaseEstimator, TransformerMixin):
    """Out-of-fold image ridge and PCA components of the mean photo vector.

    The ridge (standardised vector, penalty chosen by grouped CV on the training rows) predicts
    the log rent per m² and enters the trees as one column (``img_rate``), a stacked photo model
    like ``text_rate``. ``fit_transform`` cross-fits it over photo groups, so a training row
    never sees its own rent or the rent of a listing with the same photo; ``transform`` uses the
    ridge fitted on all training rows with a photo. The PCA is unsupervised and fitted once.
    Rows without a photo get NaN in every output column.

    Every input column except ``area_col`` and ``group_col`` is a vector component, so the
    column selection of the pipeline decides which backbone (or both) the block uses.

    Args:
        area_col: Living area (m²), turns the log rent into the log rent per m².
        group_col: Photo group (:func:`photo_groups`); ``None``: every row is its own group.
        n_pca: PCA components (0: none).
        ridge: Add the out-of-fold ridge column.
        alphas: Candidate ridge penalties.
        n_folds: Folds of the cross-fitting and of the penalty search.
        random_state: Seed of the PCA and the folds.
        prefix: Prefix of the output columns (``<prefix>_rate``, ``<prefix>_pc_<i>``), so that
            several image blocks (listing photos, aerial crops) can share one model matrix.
    """

    def __init__(
        self,
        area_col: str = "area",
        group_col: str | None = GROUP_COL,
        n_pca: int = 16,
        ridge: bool = True,
        alphas: Sequence[float] = RIDGE_ALPHAS,
        n_folds: int = 5,
        random_state: int = RANDOM_STATE,
        prefix: str = "img",
    ) -> None:
        self.area_col = area_col
        self.group_col = group_col
        self.n_pca = n_pca
        self.ridge = ridge
        self.alphas = alphas
        self.n_folds = n_folds
        self.random_state = random_state
        self.prefix = prefix

    def _parts(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols = [c for c in X.columns if c not in (self.area_col, self.group_col)]
        V = X[cols].to_numpy(np.float64)
        ok = ~np.isnan(V).any(axis=1)
        groups = X[self.group_col].to_numpy() if self.group_col else np.arange(len(X))
        return V, ok, groups

    def _rate(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, float) - np.log(X[self.area_col].to_numpy(float))

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        """Fit PCA, penalty and ridge on the rows of ``X`` with a photo (``y``: log rent)."""
        V, ok, groups = self._parts(X)
        if not ok.any():
            raise ValueError("No row with a photo vector")
        if self.n_pca:
            self.pca_ = PCA(self.n_pca, random_state=self.random_state).fit(V[ok])
        if self.ridge:
            rate = self._rate(X, y)[ok]
            self.alpha_ = choose_alpha(V[ok], rate, groups[ok], self.alphas, self.n_folds,
                                       self.random_state)  # fmt: skip
            self.ridge_ = _rate_ridge(self.alpha_).fit(V[ok], rate)
        return self

    def _frame(self, X: pd.DataFrame, rate: np.ndarray | None) -> pd.DataFrame:
        V, ok, _ = self._parts(X)
        cols: dict[str, np.ndarray] = {}
        if self.ridge:
            if rate is None:
                rate = np.full(len(X), np.nan)
                if ok.any():
                    rate[ok] = self.ridge_.predict(V[ok])
            cols[f"{self.prefix}_rate"] = rate
        if self.n_pca:
            pcs = np.full((len(X), self.n_pca), np.nan)
            if ok.any():
                pcs[ok] = self.pca_.transform(V[ok])
            cols |= {f"{self.prefix}_pc_{i}": pcs[:, i] for i in range(self.n_pca)}
        return pd.DataFrame(cols, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Image features of new rows with the models fitted on all training rows."""
        return self._frame(X, None)

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Fit, then return training features with a cross-fitted ``img_rate`` column."""
        self.fit(X, y)
        if not self.ridge:
            return self._frame(X, None)
        V, ok, groups = self._parts(X)
        rate, pos = self._rate(X, y), np.flatnonzero(ok)
        oof = np.full(len(X), np.nan)
        for tr, va in _group_folds(groups[ok], self.n_folds, self.random_state):
            model = _rate_ridge(self.alpha_).fit(V[pos[tr]], rate[pos[tr]])
            oof[pos[va]] = model.predict(V[pos[va]])
        return self._frame(X, oof)

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Output column names (see :func:`image_feature_names`)."""
        return np.asarray(image_feature_names(self.n_pca, self.ridge, self.prefix), dtype=object)


def _block_input(block: ImageFeatures, vector_cols: Sequence[str]) -> list[str]:
    return [*vector_cols, block.area_col, *([block.group_col] if block.group_col else [])]


def make_image_te_lgbm(
    features: Sequence[str],
    te_cols: Sequence[str],
    vector_cols: Sequence[str],
    params: dict[str, object] | None = None,
    monotone_increasing: Sequence[str] = (),
    image_features: ImageFeatures | None = None,
    text_features: TextFeatures | None = None,
    extra_blocks: Sequence[tuple[ImageFeatures, Sequence[str]]] = (),
) -> Pipeline:
    """LightGBM-TE (:func:`rentml.models.make_te_lgbm`) plus the image block, optionally text.

    The model matrix has the encoded ``te_cols``, the text columns (with ``text_features``),
    the image columns, the columns of each ``extra_blocks`` entry (another :class:`ImageFeatures`
    with its own ``prefix`` and vector columns, e.g. aerial crops), then ``features``;
    ``pipe[:-1]`` builds it for new rows. Group columns are read by the image steps only and
    never reach the trees.
    """
    img = image_features if image_features is not None else ImageFeatures()
    te = TargetEncoder(target_type="continuous", random_state=RANDOM_STATE)
    steps: list[tuple] = [("te", te, list(te_cols))]
    columns = [*te_cols]
    if text_features is not None:
        steps.append(("text", text_features, [text_features.text_col, text_features.area_col]))
        columns += text_feature_names(text_features.n_svd, text_features.ridge)
    blocks = [(img, vector_cols), *extra_blocks]
    prefixes = [block.prefix for block, _ in blocks]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"image blocks need distinct prefixes, got {prefixes}")
    for k, (block, cols) in enumerate(blocks):
        steps.append(("image" if k == 0 else f"image_{block.prefix}", block,
                      _block_input(block, cols)))  # fmt: skip
        columns += image_feature_names(block.n_pca, block.ridge, block.prefix)
    steps.append(("num", "passthrough", list(features)))
    columns += [*features]
    encode = ColumnTransformer(steps, verbose_feature_names_out=False)
    monotone = monotone_vector(columns, monotone_increasing) if monotone_increasing else None
    return Pipeline([("encode", encode.set_output(transform="pandas")),
                     ("model", make_lgbm(params, monotone))])  # fmt: skip
