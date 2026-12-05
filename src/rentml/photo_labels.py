"""Readable photo labels per listing from the CLIP vectors (zero-shot, no training).

:mod:`rentml.images` turns the photos into an opaque feature block (``img_rate`` and PCA). This
module names what the photos show, so the photos can **check and complete** listing attributes:
the room type of every photo (floor plan, kitchen, balcony ...), the kind of view and a condition
score (modern vs. dated interior). A visual check of 20 random photos per label (local, not
shown): balcony about 13/20 right (facades and windows are the errors), lake view 17/20,
the dated end of the condition score shows lived-in older interiors. Labels come from
the cosine of the stored CLIP ViT-B/32 photo vector to short English prompts
(:func:`rentml.images.zero_shot_probs`); no photo is decoded again.

The photos are copyrighted (``docs/BILDATEN.md``): the labels stay local in ``data/interim`` and
are not served by the app. Run ``uv run python -m rentml.photo_labels``.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rentml import images
from rentml.config import INTERIM

logger = logging.getLogger(__name__)

BACKBONE = "clip_b32"
LISTING_FILE = INTERIM / "photo_labels.parquet"
PHOTO_FILE = INTERIM / "photo_labels_files.parquet"  # one row per distinct file, for audits
PHOTO_TYPES = {
    "floor_plan": "a floor plan drawing of an apartment",
    "kitchen": "a photo of a kitchen",
    "bathroom": "a photo of a bathroom",
    "living_room": "a photo of a living room",
    "bedroom": "a photo of a bedroom",
    "empty_room": "a photo of an empty room",
    "hallway": "a photo of a hallway or staircase",
    "balcony": "a photo of a balcony or terrace",
    "exterior": "a photo of the outside of a residential building",
    "view": "a photo of a landscape view",
    "garden": "a photo of a garden",
    "other": "a map, a logo or a page of text",
}
VIEW_KINDS = {
    "lake": "a view of a lake",
    "mountain": "a view of mountains",
    "city": "a view over the roofs of a city",
}
# name -> (positive, negative) prompt; score = cosine difference. A "3D rendering vs. photo"
# pair was dropped: only 6 of 20 sampled photos above 0.5 were renderings (staged photos score
# high too).
CONTRASTS = {
    "modern": (
        "a photo of a modern, newly renovated, luxurious apartment",
        "a photo of an old, dated, worn apartment",
    ),
}
INTERIOR = ("kitchen", "bathroom", "living_room", "bedroom", "empty_room")


@dataclass(frozen=True)
class PromptVectors:
    """L2-normalised CLIP text vectors of :data:`PHOTO_TYPES`, :data:`VIEW_KINDS`, contrasts."""

    types: np.ndarray
    views: np.ndarray
    contrasts: dict[str, np.ndarray]  # name -> (2, dim): positive, negative


def all_prompts() -> list[str]:
    """Every prompt in the order :func:`split_prompt_vectors` expects."""
    pairs = [p for pair in CONTRASTS.values() for p in pair]
    return [*PHOTO_TYPES.values(), *VIEW_KINDS.values(), *pairs]


def split_prompt_vectors(vectors: np.ndarray) -> PromptVectors:
    """Split the text vectors of :func:`all_prompts` into their groups."""
    n_t, n_v = len(PHOTO_TYPES), len(VIEW_KINDS)
    rest = vectors[n_t + n_v :]
    contrasts = {name: rest[2 * i : 2 * i + 2] for i, name in enumerate(CONTRASTS)}
    return PromptVectors(vectors[:n_t], vectors[n_t : n_t + n_v], contrasts)


def label_photos(vectors: np.ndarray, prompts: PromptVectors) -> pd.DataFrame:
    """Zero-shot labels of photo vectors.

    Args:
        vectors: L2-normalised CLIP photo vectors (one row per photo).
        prompts: Text vectors of :func:`split_prompt_vectors`.

    Returns:
        ``photo_type`` (key of :data:`PHOTO_TYPES`), ``type_prob``, ``view_kind`` (only for view
        photos) and the cosine difference ``modern_score``.
    """
    vec = np.asarray(vectors, dtype=np.float32)
    probs = images.zero_shot_probs(vec, prompts.types)
    view = images.zero_shot_probs(vec, prompts.views).argmax(axis=1)
    photo_type = np.array(list(PHOTO_TYPES))[probs.argmax(axis=1)]
    pos, neg = prompts.contrasts["modern"]
    return pd.DataFrame(
        {
            "photo_type": photo_type,
            "type_prob": probs.max(axis=1),
            "view_kind": np.where(photo_type == "view", np.array(list(VIEW_KINDS))[view], None),
            "modern_score": vec @ (pos - neg),
        }
    )


def listing_labels(photos: pd.DataFrame) -> pd.DataFrame:
    """Aggregate photo labels per listing.

    Args:
        photos: One row per photo with ``listing_id`` and the columns of :func:`label_photos`.

    Returns:
        Indexed by ``listing_id``: ``n_photos``; ``photo_<type>`` = number of photos per type;
        ``photo_view_<kind>`` (0/1); ``modern_score`` (mean over interior photos, NaN without
        one).
    """
    g = photos.groupby("listing_id")
    counts = pd.crosstab(photos["listing_id"], photos["photo_type"])
    counts = counts.reindex(columns=list(PHOTO_TYPES), fill_value=0).add_prefix("photo_")
    views = pd.crosstab(photos["listing_id"], photos["view_kind"]).gt(0).astype("int8")
    views = views.reindex(index=counts.index, columns=list(VIEW_KINDS), fill_value=0)
    interior = photos[photos["photo_type"].isin(INTERIOR)]
    out = counts.join(views.add_prefix("photo_view_"))
    out.insert(0, "n_photos", g.size())
    out["modern_score"] = interior.groupby("listing_id")["modern_score"].mean()
    return out.rename_axis("listing_id")


def build(manifest: pd.DataFrame, prompts: PromptVectors) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels for every usable photo of ``manifest`` and their per-listing aggregates.

    Args:
        manifest: :func:`rentml.images.load_manifest`.
        prompts: Prompt vectors.

    Returns:
        ``(files, listings)``: one row per distinct usable file (``sha256`` plus labels) and the
        output of :func:`listing_labels`.
    """
    files, vectors = images.load_store(BACKBONE)
    ok = files["ok"].to_numpy()
    labels = label_photos(np.asarray(vectors[ok], dtype=np.float32), prompts)
    labels.insert(0, "sha256", files.loc[ok, "sha256"].to_numpy())
    photos = manifest[["listing_id", "position", "sha256"]].merge(labels, on="sha256")
    return labels, listing_labels(photos)


def main() -> None:
    """Label all photos of the manifest and write :data:`LISTING_FILE` and :data:`PHOTO_FILE`."""
    from rentml.image_embed import embed_texts  # PyTorch: optional, only needed here

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=LISTING_FILE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prompts = split_prompt_vectors(embed_texts(all_prompts(), BACKBONE))
    files, listings = build(images.load_manifest(), prompts)
    files.to_parquet(PHOTO_FILE, index=False)
    listings.to_parquet(args.out)
    logger.info("%d files, %d listings -> %s", len(files), len(listings), args.out)


if __name__ == "__main__":
    main()
