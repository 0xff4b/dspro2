"""Tests for rentml.aerial_house (synthetic crops and tiles, no network)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rentml.aerial import POS_KEY, Scale, tile_keys, tile_path
from rentml.aerial_house import (
    crop_metrics,
    disk,
    house_features,
    hsv,
    pool_areas,
    pool_mask,
    vegetation_mask,
)

LAWN, POOL, LAKE, ROOF = (80, 140, 60), (90, 200, 220), (40, 70, 90), (120, 120, 120)
SOLAR = (95, 115, 130)  # value 0.51, saturation 0.27, hue 206°
RES = 0.25


def _crop() -> np.ndarray:
    """Lawn with a 5 x 10 m pool in the centre, a pool too far away, a blue car and a lake."""
    rgb = np.empty((224, 224, 3), np.uint8)
    rgb[:] = LAWN
    rgb[100:120, 90:130] = POOL  # 20 x 40 px = 50 m², at the centre
    rgb[2:22, 2:42] = POOL  # same size, 34 m from the centre
    rgb[150:156, 150:168] = POOL  # 6.75 m², a car
    rgb[180:224, :] = POOL  # 616 m², a lake shore in turquoise
    return rgb


def test_hsv_of_primary_colours() -> None:
    h, s, v = hsv(np.array([[[0, 0, 255], [0, 255, 255], [128, 128, 128]]], np.uint8))
    np.testing.assert_allclose(h[0], [240.0, 180.0, 0.0])
    np.testing.assert_allclose(s[0], [1.0, 1.0, 0.0])
    np.testing.assert_allclose(v[0, 2], 128 / 255)


def test_pool_mask_takes_turquoise_only() -> None:
    rgb = np.array([[POOL, LAKE, LAWN, ROOF]], np.uint8)
    assert pool_mask(rgb)[0].tolist() == [True, False, False, False]


def test_vegetation_mask_takes_green_only() -> None:
    rgb = np.array([[LAWN, ROOF, POOL, (0, 0, 0)]], np.uint8)
    assert vegetation_mask(rgb)[0].tolist() == [True, False, False, False]


def test_pool_areas_keep_the_central_pool_only() -> None:
    areas = pool_areas(_crop(), RES)
    np.testing.assert_allclose(areas, [50.0])


def test_pool_areas_reject_thin_streaks() -> None:
    rgb = np.empty((224, 224, 3), np.uint8)
    rgb[:] = LAWN
    for i in range(60, 160):
        rgb[i, i - 2 : i + 3] = POOL  # a diagonal river, 25 m², fill of its box below 0.1
    assert len(pool_areas(rgb, RES)) == 0


def test_pool_areas_reject_dull_solar_panels() -> None:
    rgb = np.empty((224, 224, 3), np.uint8)
    rgb[:] = ROOF
    rgb[100:124, 90:134] = SOLAR  # 66 m² of dull blue-grey passes the pixel rule only
    assert pool_mask(rgb)[110, 110]
    assert len(pool_areas(rgb, RES)) == 0


def test_crop_metrics_report_pool_and_green_share() -> None:
    out = crop_metrics(_crop(), RES)
    assert out["aer_pool_m2"] == pytest.approx(50.0)
    assert out["aer_n_pools"] == 1
    inner = disk(224, 25.0 / RES)
    expected = vegetation_mask(_crop())[inner].mean()
    assert out["aer_green_share"] == pytest.approx(expected)
    assert 0.5 < out["aer_green_share"] < 0.9


def test_house_features_reads_tiles_and_marks_missing(tmp_path: Path) -> None:
    scale = Scale(27, RES)
    pos = pd.DataFrame({POS_KEY: ["a", "b"], "east": [2_600_010.0, 2_700_010.0],
                        "north": [1_200_010.0, 1_200_010.0]})  # fmt: skip
    for _, col, row in tile_keys(pos["east"].iloc[:1], pos["north"].iloc[:1], scale).to_numpy():
        path = tile_path(27, col, row, tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (256, 256), LAWN).save(path, format="JPEG", quality=95)
    out = house_features(pos, scale, tmp_path)
    assert out.index.tolist() == ["a", "b"]
    assert out.loc["a", "aer_n_pools"] == 0 and out.loc["a", "aer_green_share"] > 0.99
    assert out.loc["b"].isna().all()  # no tile cached


def test_pool_areas_reject_blue_objects_on_asphalt_and_dark_blue() -> None:
    rgb = np.empty((224, 224, 3), np.uint8)
    rgb[:] = ROOF  # asphalt or paving all around: no garden
    rgb[100:120, 90:130] = POOL
    assert len(pool_areas(rgb, RES)) == 0
    rgb[:] = LAWN
    rgb[100:120, 90:130] = (30, 60, 160)  # deep blue, value 0.63: a car or a tarp
    assert len(pool_areas(rgb, RES)) == 0
