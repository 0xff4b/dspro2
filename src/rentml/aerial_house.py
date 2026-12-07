"""Pools and gardens of houses from SWISSIMAGE crops (pixel rules, no learned model).

The Comparis flags ``has_swimming_pools`` and ``has_garden`` say whether an advert *mentions* a
pool or a garden, so "False" mostly means "not mentioned". At 0.25 m per pixel
(:data:`rentml.aerial.HOUSE`, a 56 m crop around the listing position) both are visible from
above:

- **Pool:** connected areas of bright turquoise water (hue, saturation, brightness and a blue
  excess over red) of a plausible size and shape whose centre lies within ``radius_m`` of the
  position. Lakes are darker and larger, blue cars and roofs smaller or less turquoise.
- **Garden:** the share of vegetation pixels (excess green index) within ``radius_m``. Lawns and
  trees both count; the house itself and paved areas do not.

The thresholds are calibrated visually on contact sheets of house crops (adverts that mention
a pool, detections and random houses); ``notebooks/dspro2_aerial_house.ipynb`` compares the
detections with the advert flags. Aerial images © swisstopo (SWISSIMAGE), OGD.

Run ``uv run python -m rentml.aerial_house`` after the house tile download.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from rentml import aerial
from rentml.config import INTERIM

logger = logging.getLogger(__name__)

FEATURE_FILE = INTERIM / "aerial_house.parquet"
RADIUS_M = 25.0  # around the address point: the house, its garden and part of the neighbours
POOL_COLS = ("aer_pool_m2", "aer_n_pools", "aer_green_share")


@dataclass(frozen=True)
class PoolRule:
    """Pixel and component thresholds of pool water (hue in degrees, the rest on a 0-1 scale)."""

    hue: tuple[float, float] = (135.0, 230.0)  # mint green (pale pools) to blue (liner pools)
    min_saturation: float = 0.2
    min_value: float = 0.45
    min_blue_excess: float = 0.03  # blue minus red: lawns and trees have less blue than red
    min_green_excess: float = 0.05  # green minus red: grey-blue roofs and shadows have none
    min_m2: float = 10.0  # a small pool is 3 x 4 m; a car is about 8 m²
    max_m2: float = 250.0  # larger blue areas are lakes, rivers or roofs
    min_fill: float = 0.45  # component area / bounding box: rectangles and ovals, not streaks
    # per component (median): solar panels are dull blue-grey (value 0.47-0.57, saturation
    # 0.23-0.25 in the calibration crops); pools are bright or vividly coloured
    bright_value: float = 0.7
    vivid_saturation: float = 0.3
    # deep blue and not bright: cars, containers and tarps (hue 222-225, value 0.62-0.71)
    dark_blue_hue: float = 218.0
    dark_blue_value: float = 0.75
    # a pool lies in a garden: vegetation share of the ring around it (calibration: 15 pools
    # >= 0.15; blue objects between parked cars or houses 0.0 and 0.13)
    ring_m: float = 4.0
    min_ring_vegetation: float = 0.14


POOL_RULE = PoolRule()
MIN_EXG = 0.04  # excess green 2g - r - b on chromatic coordinates


def hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue (degrees), saturation and value (0-1) of a uint8 or 0-1 float RGB image."""
    x = np.asarray(rgb, np.float64)
    if x.max(initial=0) > 1.0:
        x = x / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=-1)
    delta = v - x.min(axis=-1)
    s = np.divide(delta, v, out=np.zeros_like(v), where=v > 0)
    safe = np.where(delta > 0, delta, 1.0)
    h = np.select(
        [delta == 0, v == r, v == g],
        [0.0, ((g - b) / safe) % 6, (b - r) / safe + 2],
        default=(r - g) / safe + 4,
    )
    return 60.0 * h, s, v


def pool_mask(rgb: np.ndarray, rule: PoolRule = POOL_RULE) -> np.ndarray:
    """Pixels that look like pool water (bright turquoise)."""
    h, s, v = hsv(rgb)
    x = np.asarray(rgb, np.float64) / (255.0 if np.asarray(rgb).max(initial=0) > 1 else 1.0)
    return ((h >= rule.hue[0]) & (h <= rule.hue[1]) & (s >= rule.min_saturation)
            & (v >= rule.min_value) & (x[..., 2] - x[..., 0] >= rule.min_blue_excess)
            & (x[..., 1] - x[..., 0] >= rule.min_green_excess))  # fmt: skip


def vegetation_mask(rgb: np.ndarray, min_exg: float = MIN_EXG) -> np.ndarray:
    """Pixels with an excess green index above ``min_exg`` and green as the strongest channel.

    The second condition keeps turquoise water out: its excess green is positive too.
    """
    x = np.asarray(rgb, np.float64)
    total = x.sum(axis=-1)
    chrom = np.divide(x, total[..., None], out=np.zeros_like(x), where=total[..., None] > 0)
    exg = 2 * chrom[..., 1] - chrom[..., 0] - chrom[..., 2]
    green_top = (x[..., 1] > x[..., 0]) & (x[..., 1] > x[..., 2])
    return (exg > min_exg) & green_top


def disk(size: int, radius_px: float) -> np.ndarray:
    """Boolean disk of ``radius_px`` around the centre of a ``size`` x ``size`` grid."""
    centre = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size]
    return (yy - centre) ** 2 + (xx - centre) ** 2 <= radius_px**2


def pool_areas(
    rgb: np.ndarray, resolution: float, radius_m: float = RADIUS_M, rule: PoolRule = POOL_RULE
) -> np.ndarray:
    """Areas (m²) of the pool-like components whose centre lies within ``radius_m``.

    The pixel mask of :func:`pool_mask` is opened with a 3 x 3 square, so single pixels and
    thin lines vanish. A component is kept if its size, fill of the bounding box, distance,
    median colour and the vegetation around it fit ``rule``.
    """
    clean = ndimage.binary_opening(pool_mask(rgb, rule), structure=np.ones((3, 3), bool))
    labels, n = ndimage.label(clean, structure=np.ones((3, 3), int))
    if n == 0:
        return np.zeros(0)
    index = np.arange(1, n + 1)
    pixels = ndimage.sum_labels(clean, labels, index)
    centres = np.array(ndimage.center_of_mass(clean, labels, index))
    boxes = ndimage.find_objects(labels)
    box_px = np.array([(b[0].stop - b[0].start) * (b[1].stop - b[1].start) for b in boxes])
    hue, sat, val = hsv(rgb)
    med_val = ndimage.median(val, labels, index)
    vivid = (med_val >= rule.bright_value) | (
        ndimage.median(sat, labels, index) >= rule.vivid_saturation
    )
    dark_blue = (ndimage.median(hue, labels, index) >= rule.dark_blue_hue) & (
        med_val < rule.dark_blue_value
    )
    centre = (np.array(clean.shape) - 1) / 2
    dist_m = np.linalg.norm(centres - centre, axis=1) * resolution
    area = pixels * resolution**2
    keep = ((area >= rule.min_m2) & (area <= rule.max_m2) & (pixels / box_px >= rule.min_fill)
            & (dist_m <= radius_m) & vivid & ~dark_blue)  # fmt: skip
    veg = vegetation_mask(rgb)
    steps = max(1, round(rule.ring_m / resolution))
    for i in np.flatnonzero(keep):  # few candidates per crop; the dilation is the costly step
        comp = labels == i + 1
        ring = ndimage.binary_dilation(comp, iterations=steps) & ~comp
        keep[i] = veg[ring].mean() >= rule.min_ring_vegetation
    return area[keep]


def crop_metrics(
    rgb: np.ndarray, resolution: float, radius_m: float = RADIUS_M, rule: PoolRule = POOL_RULE
) -> dict[str, float]:
    """Pool area, number of pools and vegetation share around the centre of one crop."""
    areas = pool_areas(rgb, resolution, radius_m, rule)
    area = disk(rgb.shape[0], radius_m / resolution)
    green = float(vegetation_mask(rgb)[area].mean())
    return {"aer_pool_m2": float(areas.sum()), "aer_n_pools": float(len(areas)),
            "aer_green_share": green}  # fmt: skip


def house_features(
    pos: pd.DataFrame,
    scale: aerial.Scale = aerial.HOUSE,
    root: Path = aerial.TILE_DIR,
    radius_m: float = RADIUS_M,
    rule: PoolRule = POOL_RULE,
) -> pd.DataFrame:
    """:func:`crop_metrics` for every position (``pos_key``, ``east``, ``north``).

    Returns:
        One row per position, indexed by ``pos_key``; NaN where a tile of the crop is missing.
    """
    rows = []
    for east, north in pos[["east", "north"]].to_numpy():
        try:
            rgb = aerial.load_crop(east, north, scale, root)
        except FileNotFoundError:
            rows.append(dict.fromkeys(POOL_COLS, np.nan))
            continue
        rows.append(crop_metrics(rgb, scale.resolution, radius_m, rule))
    return pd.DataFrame(rows, index=pd.Index(pos[aerial.POS_KEY], name=aerial.POS_KEY))


def main() -> None:
    """Compute pool and garden features for the precise positions of purchase houses."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=FEATURE_FILE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pos = aerial.table_positions(["buy"], category="house")
    feats = house_features(pos)
    feats.reset_index().to_parquet(args.out, index=False)
    logger.info("%d positions, %d with a crop, %d with a pool -> %s", len(feats),
                int(feats["aer_green_share"].notna().sum()), int(feats["aer_n_pools"].gt(0).sum()),
                args.out)  # fmt: skip


if __name__ == "__main__":
    main()
