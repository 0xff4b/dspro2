"""Tests for rentml.photo_labels (synthetic vectors, no model and no photo)."""

import numpy as np
import pandas as pd

from rentml import photo_labels


def _prompts() -> photo_labels.PromptVectors:
    n = len(photo_labels.all_prompts())
    return photo_labels.split_prompt_vectors(np.eye(n, 32, dtype=np.float32))


def test_split_prompt_vectors_groups() -> None:
    prompts = _prompts()
    assert prompts.types.shape[0] == len(photo_labels.PHOTO_TYPES)
    assert prompts.views.shape[0] == len(photo_labels.VIEW_KINDS)
    assert set(prompts.contrasts) == set(photo_labels.CONTRASTS)
    assert all(v.shape[0] == 2 for v in prompts.contrasts.values())


def test_label_photos_types_views_and_contrasts() -> None:
    prompts = _prompts()
    kitchen = prompts.types[list(photo_labels.PHOTO_TYPES).index("kitchen")]
    view = prompts.types[list(photo_labels.PHOTO_TYPES).index("view")] + prompts.views[0]
    rendered = kitchen + prompts.contrasts["modern"][1]
    vectors = np.stack([kitchen, view / np.linalg.norm(view), rendered / np.linalg.norm(rendered)])
    out = photo_labels.label_photos(vectors, prompts)
    assert out["photo_type"].tolist() == ["kitchen", "view", "kitchen"]
    assert out["view_kind"].tolist() == [None, "lake", None]
    assert out.loc[2, "modern_score"] < 0 == out.loc[0, "modern_score"]


def test_listing_labels_aggregates() -> None:
    photos = pd.DataFrame(
        {
            "listing_id": [1, 1, 1, 2],
            "photo_type": ["kitchen", "view", "floor_plan", "balcony"],
            "view_kind": [None, "mountain", None, None],
            "modern_score": [0.05, 0.0, 0.0, 0.02],
        }
    )
    out = photo_labels.listing_labels(photos)
    assert out.loc[1, "n_photos"] == 3 and out.loc[1, "photo_floor_plan"] == 1
    assert out.loc[1, "photo_view_mountain"] == 1 and out.loc[2, "photo_view_mountain"] == 0
    assert out.loc[1, "modern_score"] == 0.05 and np.isnan(out.loc[2, "modern_score"])
    assert out.loc[2, "photo_balcony"] == 1 and out.loc[2, "photo_kitchen"] == 0
