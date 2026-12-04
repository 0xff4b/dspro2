"""Tests for rentml.aerial (synthetic tiles and a fake HTTP session, no network)."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rentml.aerial import (
    POS_KEY,
    Scale,
    download_tiles,
    listing_vectors,
    load_crop,
    load_store,
    position_groups,
    position_keys,
    positions,
    tile_keys,
    tile_path,
    tile_url,
)

LUCERNE = (2_666_200.0, 1_211_300.0)  # station; tile 1923/1083 at 0.5 m checked on the server
FINE = Scale(26, 0.5)


def _listings() -> pd.DataFrame:
    return pd.DataFrame({
        "east": [2_600_000.4, 2_600_000.2, 2_700_000.0, 2_650_000.0, np.nan],
        "north": [1_200_000.0, 1_199_999.9, 1_250_000.0, 1_210_000.0, 1_200_000.0],
        "coord_precise": [1, 1, 1, 0, 1],
    }, index=[10, 11, 12, 13, 14])  # fmt: skip


def test_position_keys_round_and_skip_imprecise() -> None:
    keys = position_keys(_listings())
    assert keys.loc[10] == keys.loc[11] == "2600000_1200000"
    assert keys.loc[12] == "2700000_1250000"
    assert keys.loc[[13, 14]].isna().all()  # centroid and missing coordinate


def test_positions_are_distinct_and_sorted() -> None:
    pos = positions(_listings())
    assert pos[POS_KEY].tolist() == ["2600000_1200000", "2700000_1250000"]
    assert pos[["east", "north"]].to_numpy().tolist() == [[2_600_000, 1_200_000],
                                                          [2_700_000, 1_250_000]]  # fmt: skip


def test_position_groups_share_a_key_and_isolate_missing() -> None:
    groups = position_groups(position_keys(_listings()))
    assert groups[0] == groups[1]
    assert len(set(groups[[0, 2, 3, 4]])) == 4


def test_tile_keys_match_the_server_grid() -> None:
    tiles = tile_keys([LUCERNE[0]], [LUCERNE[1]], FINE)
    assert tiles.to_numpy().tolist() == [[26, 1923, 1083], [26, 1923, 1084]]
    assert tile_url(26, 1923, 1083).endswith("/2056/26/1923/1083.jpeg")


def test_tile_keys_deduplicate_neighbours() -> None:
    tiles = tile_keys([LUCERNE[0], LUCERNE[0] + 1.0], [LUCERNE[1]] * 2, FINE)
    assert len(tiles) == 2


def _write_tile(root: Path, col: int, row: int, rgb: tuple[int, int, int]) -> None:
    path = tile_path(FINE.zoom, col, row, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (256, 256), rgb).save(path, format="JPEG", quality=95)


def test_load_crop_mosaics_the_tiles(tmp_path: Path) -> None:
    _write_tile(tmp_path, 1923, 1083, (255, 0, 0))
    _write_tile(tmp_path, 1923, 1084, (0, 0, 255))
    crop = load_crop(*LUCERNE, FINE, tmp_path)
    assert crop.shape == (224, 224, 3) and crop.dtype == np.uint8
    assert crop[:210, :, 0].mean() > 240 and crop[:210, :, 2].mean() < 15  # 216 rows of 1083
    assert crop[220:, :, 2].mean() > 240 and crop[220:, :, 0].mean() < 15


def test_load_crop_without_tile_raises(tmp_path: Path) -> None:
    _write_tile(tmp_path, 1923, 1083, (255, 0, 0))
    with pytest.raises(FileNotFoundError):
        load_crop(*LUCERNE, FINE, tmp_path)


@dataclass
class _Response:
    status_code: int
    content: bytes = b""
    headers: dict = field(default_factory=dict)


@dataclass
class _Session:
    """Answers each URL with the next response of its queue and records the calls."""

    queues: dict[str, list[_Response]]
    calls: list[str] = field(default_factory=list)

    def get(self, url: str, timeout: float) -> _Response:
        self.calls.append(url)
        return self.queues[url].pop(0)


def test_download_tiles_caches_marks_missing_and_skips_known(tmp_path: Path) -> None:
    jpeg = {"Content-Type": "image/jpeg"}
    tiles = pd.DataFrame({"zoom": 26, "col": [1, 2, 3, 4], "row": 5})
    _write_tile(tmp_path, 3, 5, (0, 255, 0))  # already cached
    marker = tile_path(26, 4, 5, tmp_path).with_suffix(".missing")  # 404 in an earlier run
    marker.parent.mkdir(parents=True)
    marker.touch()
    session = _Session({tile_url(26, 1, 5): [_Response(200, b"img", jpeg)],
                        tile_url(26, 2, 5): [_Response(404)]})  # fmt: skip
    status = download_tiles(tiles, tmp_path, rate=1000.0, workers=2, session=session)
    assert status.tolist() == ["ok", "missing", "cached", "missing"]
    assert tile_path(26, 1, 5, tmp_path).read_bytes() == b"img"
    assert tile_path(26, 2, 5, tmp_path).with_suffix(".missing").exists()
    assert sorted(session.calls) == [tile_url(26, 1, 5), tile_url(26, 2, 5)]


def test_download_tiles_retries_after_server_error(tmp_path: Path) -> None:
    url = tile_url(26, 1, 5)
    session = _Session({url: [_Response(503, headers={"Retry-After": "0"}),
                              _Response(200, b"img", {"Content-Type": "image/jpeg"})]})  # fmt: skip
    tiles = pd.DataFrame({"zoom": [26], "col": [1], "row": [5]})
    status = download_tiles(tiles, tmp_path, rate=1000.0, workers=1, session=session)
    assert status.tolist() == ["ok"] and len(session.calls) == 2


def test_download_tiles_gives_up_on_html_answer(tmp_path: Path) -> None:
    url = tile_url(26, 1, 5)
    session = _Session({url: [_Response(200, b"<html>", {"Content-Type": "text/html"})]})
    tiles = pd.DataFrame({"zoom": [26], "col": [1], "row": [5]})
    status = download_tiles(tiles, tmp_path, rate=1000.0, workers=1, session=session)
    assert status.tolist() == ["http_200"]
    assert not tile_path(26, 1, 5, tmp_path).exists()


def test_listing_vectors_map_keys_and_drop_unusable_crops() -> None:
    pos = pd.DataFrame({POS_KEY: ["a_1", "b_2"], "ok_near": [True, False]})
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], np.float16)
    keys = pd.Series(["b_2", "a_1", pd.NA, "zz"], dtype="string")
    out = listing_vectors(keys, pos, vectors, "near")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[1], [1.0, 0.0])
    assert np.isnan(out[[0, 2, 3]]).all()  # unusable crop, no position, unknown position


def test_load_store_length_mismatch_raises(tmp_path: Path) -> None:
    pd.DataFrame({POS_KEY: ["a_1", "b_2"], "ok_near": [True, True]}).to_parquet(
        tmp_path / "positions.parquet"
    )
    np.save(tmp_path / "near_clip_b32.npy", np.zeros((3, 4), np.float16))
    with pytest.raises(ValueError, match="3 vectors for 2 positions"):
        load_store("near", "clip_b32", tmp_path)
