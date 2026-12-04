"""Tests for rentml.image_embed (decoding only; no model download, skipped without torch)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("transformers")

from rentml.image_embed import PhotoFiles, load_rgb  # noqa: E402 -- after importorskip


def test_load_rgb_resizes_short_side_and_centre_crops(tmp_path: Path) -> None:
    path = tmp_path / "wide.jpg"
    img = Image.new("RGB", (400, 200), (0, 0, 255))
    img.paste((255, 0, 0), (0, 0, 100, 200))  # red left quarter is cropped away
    img.save(path, quality=95)
    arr = load_rgb(path, size=32)
    assert arr.shape == (32, 32, 3) and arr.dtype == np.uint8
    assert arr[:, :, 2].mean() > 200 and arr[:, :, 0].mean() < 30


def test_load_rgb_puts_transparency_on_white(tmp_path: Path) -> None:
    path = tmp_path / "plan.png"
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(path)
    assert load_rgb(path, size=16).min() == 255


def test_load_rgb_applies_exif_orientation(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (60, 30), (0, 255, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° clockwise when displayed
    img.save(path, exif=exif)
    with Image.open(path) as raw:
        assert raw.size == (60, 30)
    assert load_rgb(path, size=30).shape == (30, 30, 3)


def test_photo_files_flags_undecodable_file(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.png", tmp_path / "bad.jpg"
    Image.new("RGB", (40, 40), (10, 20, 30)).save(good)
    bad.write_bytes(b"not an image")
    files = PhotoFiles([good, bad], size=8)
    pixels, ok = files[0]
    assert ok and tuple(pixels.shape) == (3, 8, 8)
    pixels, ok = files[1]
    assert not ok and int(pixels.sum()) == 0
