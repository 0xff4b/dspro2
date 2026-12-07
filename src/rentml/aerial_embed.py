"""Frozen backbone vectors of the SWISSIMAGE crops around the listing positions (PyTorch).

The crops come from the tile cache of :mod:`rentml.aerial` (224 px at the scale's native
resolution, no resampling) and are embedded by the photo backbones of :mod:`rentml.image_embed`
(CLIP ViT-B/32 and DINOv2-S, L2-normalised). A crop counts as usable if all its tiles are cached
and it is not a uniform area (blank tiles outside the mosaic). Output in
``data/interim/aerial_embeddings/``: ``positions.parquet`` (``pos_key``, ``east``, ``north``,
``ok_<scale>``), ``<scale>_<backbone>.npy`` and ``meta.json``.

Run ``uv run python -m rentml.aerial_embed --tables rent`` after the tile download.
"""

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import UnidentifiedImageError

from rentml import aerial
from rentml.image_embed import BACKBONES, embed_dataset, model_revision

try:  # optional dl extra, as in rentml.image_embed
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:
    raise ImportError("rentml.aerial_embed needs PyTorch: run `uv sync --extra dl`") from exc

logger = logging.getLogger(__name__)

MIN_STD = 2.0  # grey-level spread below which a crop is a blank area, not an image
CROP_ERRORS = (OSError, UnidentifiedImageError, ValueError)  # FileNotFoundError is an OSError


class AerialCrops(Dataset):
    """Crops around positions as uint8 tensors ``(3, 224, 224)`` and a usable flag."""

    def __init__(
        self,
        east: Sequence[float],
        north: Sequence[float],
        scale: aerial.Scale,
        root: Path = aerial.TILE_DIR,
    ) -> None:
        self.east = np.asarray(east, float)
        self.north = np.asarray(north, float)
        self.scale = scale
        self.root = root

    def __len__(self) -> int:
        return len(self.east)

    def __getitem__(self, i: int) -> tuple["torch.Tensor", bool]:
        try:
            arr = aerial.load_crop(self.east[i], self.north[i], self.scale, self.root)
        except CROP_ERRORS:
            size = aerial.CROP_PX
            return torch.zeros(3, size, size, dtype=torch.uint8), False
        ok = float(arr.std()) >= MIN_STD
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), ok


def build_store(
    pos: pd.DataFrame,
    store: Path = aerial.STORE,
    scales: Sequence[str] = tuple(aerial.SCALES),
    names: Sequence[str] = tuple(BACKBONES),
    root: Path = aerial.TILE_DIR,
    **kwargs: object,
) -> pd.DataFrame:
    """Embed the crop of every position at every scale and write the store.

    Args:
        pos: Positions (``pos_key``, ``east``, ``north``), e.g. :func:`rentml.aerial.positions`.
        store: Output directory.
        scales: Names of :data:`rentml.aerial.SCALES`.
        names: Backbones of :data:`rentml.image_embed.BACKBONES`.
        root: Tile cache.
        **kwargs: Passed to :func:`rentml.image_embed.embed_dataset` (batch size, workers).

    Returns:
        The position table with one ``ok_<scale>`` column per scale, in vector order.
    """
    pos = pos[[aerial.POS_KEY, "east", "north"]].reset_index(drop=True)
    store.mkdir(parents=True, exist_ok=True)
    t0, dims = time.time(), {}
    for scale in scales:
        crops = AerialCrops(pos["east"], pos["north"], aerial.SCALES[scale], root)
        vectors, ok = embed_dataset(crops, names, **kwargs)
        pos[f"ok_{scale}"] = ok
        for name, arr in vectors.items():
            np.save(store / f"{scale}_{name}.npy", arr)
            dims[name] = int(arr.shape[1])
        logger.info("%s: %d of %d crops usable", scale, int(ok.sum()), len(ok))
    pos.to_parquet(store / "positions.parquet", index=False)
    meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "source": aerial.WMTS_TEMPLATE, "attribution": aerial.ATTRIBUTION,
        "crop_px": aerial.CROP_PX, "min_std": MIN_STD, "n_positions": len(pos),
        "scales": {s: {"zoom": aerial.SCALES[s].zoom, "m_per_px": aerial.SCALES[s].resolution,
                       "n_ok": int(pos[f"ok_{s}"].sum())} for s in scales},
        "backbones": {n: {"hub_id": BACKBONES[n].hub_id, "revision": model_revision(n),
                          "dim": dims[n]} for n in names},
        "seconds": round(time.time() - t0),
    }  # fmt: skip
    (store / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return pos


def main() -> None:
    """Embed the crops of the precise positions of the chosen cleaned tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", nargs="+", default=["rent"], choices=["rent", "buy"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--store", type=Path, default=aerial.STORE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("PIL").setLevel(logging.WARNING)
    pos = aerial.table_positions(args.tables)
    logger.info("%d positions in %s", len(pos), args.tables)
    build_store(pos, args.store, batch_size=args.batch_size, num_workers=args.workers)


if __name__ == "__main__":
    main()
