"""Aerial images (swisstopo SWISSIMAGE) around every listing as model input.

SWISSIMAGE is the orthophoto mosaic of Switzerland (10 cm in the lowlands, 25 cm in the Alps),
free Open Government Data since March 2021 with the attribution "© swisstopo"
(https://www.swisstopo.admin.ch/ogd-conditions). This module fetches tiles of the LV95 WMTS,
caches them under ``data/cache/swissimage/<zoom>/<col>/<row>.jpeg`` and cuts a 224 x 224 px crop
centred on every listing position at two scales:

- ``near``: 1 m per pixel (224 m square), the building and its block;
- ``wide``: 2.5 m per pixel (560 m square), the neighbourhood.

The FSDI terms of use (https://www.geo.admin.ch/en/general-terms-of-use-fsdi) set the fair-use
limit of the WMTS at 1,200 requests per minute; the downloader stays at half of that. Only
listings with a precise position (``coord_precise``) get a crop: a postcode or municipality
centroid would show an arbitrary place. :mod:`rentml.aerial_embed` turns the crops into frozen
backbone vectors and :class:`rentml.images.ImageFeatures` (``prefix="aer"``) into model columns.

Run ``uv run python -m rentml.aerial --tables rent`` to fill the tile cache.
"""

import argparse
import logging
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

from rentml import comparis
from rentml.config import CACHE, INTERIM

logger = logging.getLogger(__name__)

WMTS_TEMPLATE = (
    "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/2056/"
    "{zoom}/{col}/{row}.jpeg"
)
ORIGIN = (2_420_000.0, 1_350_000.0)  # top-left corner of the LV95 tile matrix set 2056_28
TILE_PX = 256
CROP_PX = 224  # input size of the backbones, cut without resampling
TILE_DIR = CACHE / "swissimage"
STORE = INTERIM / "aerial_embeddings"  # positions.parquet + <scale>_<backbone>.npy
ATTRIBUTION = "© swisstopo (SWISSIMAGE)"
MAX_RATE = 10.0  # requests per second; FSDI fair use for the WMTS is 1,200 per minute
USER_AGENT = "rentml-tile-cache/0.1 (student research project)"
RETRY_STATUS = (429, 500, 502, 503, 504)
POS_KEY = "pos_key"
GROUP_COL = "aer_group"


@dataclass(frozen=True)
class Scale:
    """A WMTS zoom level of the LV95 tile matrix set and its ground resolution."""

    zoom: int
    resolution: float  # metres per pixel


SCALES = {"near": Scale(25, 1.0), "wide": Scale(22, 2.5)}  # the embedded feature block
HOUSE = Scale(27, 0.25)  # 56 m crop for pools and gardens of houses (rentml.aerial_house)
ALL_SCALES = SCALES | {"house": HOUSE}


def position_keys(df: pd.DataFrame) -> pd.Series:
    """``"<east>_<north>"`` in whole LV95 metres for listings with a precise position, else NA.

    A key is shared by listings at the same address, so it doubles as the group of the
    cross-fitted aerial ridge (the same crop must not carry a rent into its own estimate).
    """
    precise = pd.to_numeric(df["coord_precise"], errors="coerce").fillna(0).astype(bool)
    precise &= df["east"].notna() & df["north"].notna()
    east = df["east"].round().astype("Int64").astype("string")
    north = df["north"].round().astype("Int64").astype("string")
    return (east + "_" + north).where(precise).astype("string").rename(POS_KEY)


def positions(df: pd.DataFrame) -> pd.DataFrame:
    """Distinct precise positions (``pos_key``, ``east``, ``north``), sorted by key."""
    keys = position_keys(df).dropna()
    parts = keys.str.split("_", expand=True).astype(float)
    out = pd.DataFrame({POS_KEY: keys.to_numpy(), "east": parts[0].to_numpy(),
                        "north": parts[1].to_numpy()})  # fmt: skip
    return out.drop_duplicates(POS_KEY).sort_values(POS_KEY).reset_index(drop=True)


def position_groups(keys: pd.Series) -> np.ndarray:
    """Integer group per listing: one per position key, a group of its own without a key."""
    codes, _ = pd.factorize(keys, use_na_sentinel=True)
    missing = codes < 0
    codes[missing] = codes.max(initial=-1) + 1 + np.arange(int(missing.sum()))
    return codes


def _window(east: np.ndarray, north: np.ndarray, scale: Scale) -> tuple[np.ndarray, np.ndarray]:
    # global pixel indices of the crop's top-left corner (columns grow east, rows grow south)
    px = (np.asarray(east, float) - ORIGIN[0]) / scale.resolution - CROP_PX / 2
    py = (ORIGIN[1] - np.asarray(north, float)) / scale.resolution - CROP_PX / 2
    return np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)


def tile_keys(east: Sequence[float], north: Sequence[float], scale: Scale) -> pd.DataFrame:
    """Distinct tiles (``zoom``, ``col``, ``row``) that the crops around the points touch.

    A crop is smaller than a tile, so its four corners name every tile it needs (one to four).
    """
    px, py = _window(np.asarray(east), np.asarray(north), scale)
    corners = [pd.DataFrame({"col": (px + dx) // TILE_PX, "row": (py + dy) // TILE_PX})
               for dx in (0, CROP_PX - 1) for dy in (0, CROP_PX - 1)]  # fmt: skip
    out = pd.concat(corners).drop_duplicates().sort_values(["col", "row"])
    return out.assign(zoom=scale.zoom)[["zoom", "col", "row"]].reset_index(drop=True)


def tile_path(zoom: int, col: int, row: int, root: Path = TILE_DIR) -> Path:
    """Cache file of a tile; a ``.missing`` file next to it marks a tile the server lacks."""
    return root / str(zoom) / str(col) / f"{row}.jpeg"


def tile_url(zoom: int, col: int, row: int) -> str:
    """WMTS URL of a SWISSIMAGE tile in the LV95 tile matrix set."""
    return WMTS_TEMPLATE.format(zoom=zoom, col=col, row=row)


class _Pacer:
    """Spaces requests of all threads at least ``1 / rate`` seconds apart."""

    def __init__(self, rate: float) -> None:
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next)
            self.next = slot + self.interval
        time.sleep(max(0.0, slot - now))


def _fetch(session: requests.Session, url: str, path: Path, pacer: _Pacer, retries: int) -> str:
    for attempt in range(retries + 1):
        pacer.wait()
        try:
            resp = session.get(url, timeout=30)
        except requests.RequestException as exc:
            logger.warning("%s: %s", url, exc)
            time.sleep(2**attempt)
            continue
        if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image/"):
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(f"{path.name}.part")
            part.write_bytes(resp.content)
            part.replace(path)
            return "ok"
        if resp.status_code == 404:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".missing").touch()
            return "missing"
        if resp.status_code not in RETRY_STATUS:
            return f"http_{resp.status_code}"
        time.sleep(float(resp.headers.get("Retry-After", 2**attempt)))
    return "failed"


def download_tiles(
    tiles: pd.DataFrame,
    root: Path = TILE_DIR,
    rate: float = MAX_RATE,
    workers: int = 8,
    session: requests.Session | None = None,
    retries: int = 3,
) -> pd.Series:
    """Fetch every tile that is not cached yet, at most ``rate`` requests per second.

    Args:
        tiles: Columns ``zoom``, ``col``, ``row`` (e.g. from :func:`tile_keys`).
        root: Cache directory.
        rate: Upper bound of requests per second over all threads.
        workers: Parallel connections.
        session: HTTP session (a fresh one with the project's user agent if ``None``).
        retries: Further attempts after a timeout, 429 or 5xx response.

    Returns:
        Status per tile (index of ``tiles``): ``cached``, ``ok``, ``missing`` (404, also from an
        earlier run), ``http_<code>`` or ``failed``.
    """
    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
    paths = [tile_path(z, c, r, root) for z, c, r in tiles[["zoom", "col", "row"]].to_numpy()]
    status = pd.Series("cached", index=tiles.index, dtype=object)
    for i, path in zip(tiles.index, paths, strict=True):
        if path.with_suffix(".missing").exists():
            status[i] = "missing"
    todo = [(i, p) for i, p in zip(tiles.index, paths, strict=True)
            if status[i] == "cached" and not p.is_file()]  # fmt: skip
    pacer, t0 = _Pacer(rate), time.time()

    def job(item: tuple[object, Path]) -> tuple[object, str]:
        i, path = item
        zoom, col, row = tiles.loc[i, ["zoom", "col", "row"]]
        return i, _fetch(session, tile_url(zoom, col, row), path, pacer, retries)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, (i, result) in enumerate(pool.map(job, todo), start=1):
            status[i] = result
            if n % 1000 == 0:
                logger.info("%d/%d tiles, %.1f/s", n, len(todo), n / (time.time() - t0))
    return status


def load_crop(east: float, north: float, scale: Scale, root: Path = TILE_DIR) -> np.ndarray:
    """The ``CROP_PX`` x ``CROP_PX`` x 3 uint8 crop centred on a point, from cached tiles.

    Raises:
        FileNotFoundError: If a tile of the crop is not cached (or missing on the server).
    """
    px, py = (int(v[0]) for v in _window(np.array([east]), np.array([north]), scale))
    c0, r0 = px // TILE_PX, py // TILE_PX
    c1, r1 = (px + CROP_PX - 1) // TILE_PX, (py + CROP_PX - 1) // TILE_PX
    canvas = Image.new("RGB", ((c1 - c0 + 1) * TILE_PX, (r1 - r0 + 1) * TILE_PX))
    for col in range(c0, c1 + 1):
        for row in range(r0, r1 + 1):
            with Image.open(tile_path(scale.zoom, col, row, root)) as tile:
                canvas.paste(tile.convert("RGB"), ((col - c0) * TILE_PX, (row - r0) * TILE_PX))
    left, top = px - c0 * TILE_PX, py - r0 * TILE_PX
    return np.array(canvas.crop((left, top, left + CROP_PX, top + CROP_PX)))


def load_store(scale: str, backbone: str, store: Path = STORE) -> tuple[pd.DataFrame, np.ndarray]:
    """Embedded positions (``pos_key``, ``east``, ``north``, ``ok_<scale>``) and their vectors."""
    pos = pd.read_parquet(store / "positions.parquet")
    vectors = np.load(store / f"{scale}_{backbone}.npy", mmap_mode="r")
    if len(pos) != len(vectors):
        raise ValueError(f"{scale}_{backbone}: {len(vectors)} vectors for {len(pos)} positions")
    return pos, vectors


def listing_vectors(
    keys: pd.Series, pos: pd.DataFrame, vectors: np.ndarray, scale: str
) -> np.ndarray:
    """The crop vector of every listing's position (float32, NaN rows without a usable crop).

    Args:
        keys: Position key per listing (:func:`position_keys`), NA without a precise position.
        pos: Positions of :func:`load_store` (row ``i`` belongs to ``vectors[i]``).
        vectors: L2-normalised crop vectors of one scale and backbone.
        scale: Scale name; its ``ok_<scale>`` column flags crops that could be built.
    """
    rows = pd.Index(pos[POS_KEY]).get_indexer(keys.astype(object).where(keys.notna(), None))
    usable = rows >= 0
    usable[usable] = pos[f"ok_{scale}"].to_numpy(bool)[rows[usable]]
    out = np.full((len(keys), vectors.shape[1]), np.nan, np.float32)
    out[usable] = np.asarray(vectors[rows[usable]], dtype=np.float32)
    return out


def table_positions(tables: Sequence[str], category: str | None = None) -> pd.DataFrame:
    """Distinct precise positions of the listings in the given cleaned tables.

    Args:
        tables: Cleaned tables (``rent``, ``buy``).
        category: Keep only listings of this ``property_category`` (e.g. ``house``).
    """
    parts = []
    for table in tables:
        df = comparis.load_cleaned(table)
        if category is not None:
            df = df[df["property_category"].eq(category)]
        parts.append(positions(df))
    return pd.concat(parts).drop_duplicates(POS_KEY).sort_values(POS_KEY).reset_index(drop=True)


def main() -> None:
    """Fill the tile cache for the precise positions of the chosen cleaned tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", nargs="+", default=["rent"], choices=["rent", "buy"])
    parser.add_argument("--scales", nargs="+", default=list(SCALES), choices=list(ALL_SCALES))
    parser.add_argument("--category", default=None, help="property_category filter, e.g. house")
    parser.add_argument("--rate", type=float, default=MAX_RATE, help="requests per second")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="first N positions only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.rate > 20:
        parser.error("--rate above 20/s exceeds the FSDI fair-use limit of the WMTS")
    pos = table_positions(args.tables, args.category)
    if args.limit:
        pos = pos.iloc[: args.limit]
    logger.info("%d precise positions in %s (%s)", len(pos), args.tables, args.category or "all")
    for name in args.scales:
        tiles = tile_keys(pos["east"], pos["north"], ALL_SCALES[name])
        logger.info("%s: %d tiles", name, len(tiles))
        status = download_tiles(tiles, rate=args.rate, workers=args.workers)
        logger.info("%s done: %s", name, status.value_counts().to_dict())


if __name__ == "__main__":
    main()
