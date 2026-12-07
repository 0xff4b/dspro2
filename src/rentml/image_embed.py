"""Frozen backbone vectors of the listing photos (PyTorch, optional ``dl`` and ``text`` extras).

The photos are copyrighted and stay local (``docs/BILDATEN.md``): this module only reads them and
writes vectors to ``data/interim/image_embeddings/``. Every distinct file (``sha256``) is decoded
once (EXIF orientation, transparency on white, first frame of a GIF), its short side resized to
224 px and centre-cropped, then embedded by each backbone in ``eval()`` mode without gradients
(fp16 on a GPU). Both backbones see the same 224 px crop; the vectors are L2-normalised.

Run ``uv run python -m rentml.image_embed`` (all files of the manifest; ``--limit`` for a test).
"""

import argparse
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from rentml import images
from rentml.config import ROOT

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoConfig, AutoModel, AutoTokenizer, CLIPModel
except ImportError as exc:
    raise ImportError(
        "rentml.image_embed needs PyTorch and transformers: run `uv sync --extra dl --extra text`"
    ) from exc

logger = logging.getLogger(__name__)

IMAGE_SIZE = 224
DECODE_ERRORS = (OSError, UnidentifiedImageError, ValueError, SyntaxError)


@dataclass(frozen=True)
class Backbone:
    """A frozen image encoder from the Hugging Face hub and its input normalisation."""

    hub_id: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


BACKBONES = {
    "clip_b32": Backbone("openai/clip-vit-base-patch32", (0.48145466, 0.4578275, 0.40821073),
                         (0.26862954, 0.26130258, 0.27577711)),
    "dinov2_s": Backbone("facebook/dinov2-small", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}  # fmt: skip


def load_rgb(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Decode a photo as a ``size`` x ``size`` x 3 uint8 array (short side resized, centre crop).

    The EXIF orientation is applied, transparent areas become white (floor plans are often PNGs
    with alpha) and animations contribute their first frame.
    """
    with Image.open(path) as img:
        img.seek(0)
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, (255, 255, 255))
            img.paste(rgba, mask=rgba.getchannel("A"))
        else:
            img = img.convert("RGB")
    scale = size / min(img.size)
    w, h = (max(size, round(side * scale)) for side in img.size)
    img = img.resize((w, h), Image.Resampling.BICUBIC)
    left, top = (w - size) // 2, (h - size) // 2
    return np.array(img.crop((left, top, left + size, top + size)))  # writable for torch


class PhotoFiles(Dataset):
    """Photo files as uint8 tensors ``(3, size, size)`` and a flag that decoding worked."""

    def __init__(self, paths: Sequence[Path], size: int = IMAGE_SIZE) -> None:
        self.paths = list(paths)
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple["torch.Tensor", bool]:
        try:
            arr = load_rgb(self.paths[i], self.size)
        except DECODE_ERRORS as exc:
            logger.warning("cannot decode %s: %s", self.paths[i], exc)
            return torch.zeros(3, self.size, self.size, dtype=torch.uint8), False
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), True


def default_device() -> str:
    """``cuda`` if PyTorch sees a GPU, else ``cpu``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=2)  # the app embeds uploads on demand: keep CLIP and DINOv2 in memory
def _encoder(name: str, device: str) -> "torch.nn.Module":
    hub_id = BACKBONES[name].hub_id
    loader = CLIPModel if name.startswith("clip") else AutoModel
    model = loader.from_pretrained(hub_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    return model.eval().to(device=device, dtype=dtype)


def _image_vectors(model: "torch.nn.Module", pixels: "torch.Tensor") -> "torch.Tensor":
    if isinstance(model, CLIPModel):  # transformers 5: an output object, projection in pooler
        out = model.get_image_features(pixel_values=pixels).pooler_output
    else:  # DINOv2: layer-normed CLS token
        out = model(pixel_values=pixels).pooler_output
    return torch.nn.functional.normalize(out.float(), dim=-1)


def embed_files(
    paths: Sequence[Path],
    names: Sequence[str] = tuple(BACKBONES),
    batch_size: int = 256,
    num_workers: int = 12,
    device: str | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """L2-normalised vectors of every file for each backbone (float16) and a decode flag.

    Files that cannot be decoded get a zero vector and ``ok = False``.
    """
    return embed_dataset(PhotoFiles(paths), names, batch_size, num_workers, device)


def embed_dataset(
    dataset: "Dataset",
    names: Sequence[str] = tuple(BACKBONES),
    batch_size: int = 256,
    num_workers: int = 12,
    device: str | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """L2-normalised vectors of every item for each backbone (float16) and the item's flag.

    Args:
        dataset: Items ``(uint8 tensor (3, 224, 224), ok)`` like :class:`PhotoFiles`.
        names: Backbones of :data:`BACKBONES`.
        batch_size: Items per forward pass.
        num_workers: Data loader processes.
        device: ``cuda`` or ``cpu``; the GPU if PyTorch sees one when ``None``.

    Returns:
        One ``(len(dataset), dim)`` float16 matrix per backbone and the ``ok`` flags; items with
        ``ok = False`` are embedded from their zero tensor and must not be used.
    """
    n = len(dataset)
    device = device or default_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    encoders = {name: _encoder(name, device) for name in names}
    norm = {name: tuple(torch.tensor(v, device=device, dtype=dtype).view(1, 3, 1, 1)
                        for v in (BACKBONES[name].mean, BACKBONES[name].std))
            for name in names}  # fmt: skip
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                        pin_memory=device == "cuda")  # fmt: skip
    out: dict[str, np.ndarray] = {}
    ok = np.zeros(n, bool)
    start, t0 = 0, time.time()
    with torch.inference_mode():
        for step, (pixels, good) in enumerate(loader):
            x = pixels.to(device, non_blocking=True).to(dtype).div_(255)
            for name, model in encoders.items():
                mean, std = norm[name]
                vec = _image_vectors(model, (x - mean) / std).cpu().numpy()
                out.setdefault(name, np.zeros((n, vec.shape[1]), np.float16))
                out[name][start : start + len(x)] = vec
            ok[start : start + len(x)] = good.numpy()
            start += len(x)
            if step % 50 == 0:
                rate = start / max(time.time() - t0, 1e-9)
                logger.info("%d/%d items, %.0f items/s", start, n, rate)
    return out, ok


def embed_texts(
    prompts: Sequence[str], name: str = "clip_b32", device: str | None = None
) -> np.ndarray:
    """L2-normalised CLIP text vectors of ``prompts`` (for zero-shot photo labels)."""
    device = device or default_device()
    hub_id = BACKBONES[name].hub_id
    model = CLIPModel.from_pretrained(hub_id).eval().to(device)
    tokens = AutoTokenizer.from_pretrained(hub_id)(list(prompts), padding=True, return_tensors="pt")
    with torch.inference_mode():
        vec = model.get_text_features(**tokens.to(device)).pooler_output
    return torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy()


def model_revision(name: str) -> str | None:
    """Hub commit of the cached weights, so the vectors can be traced to a model version."""
    return getattr(AutoConfig.from_pretrained(BACKBONES[name].hub_id), "_commit_hash", None)


def build_store(
    manifest: pd.DataFrame,
    store: Path = images.STORE,
    names: Sequence[str] = tuple(BACKBONES),
    limit: int | None = None,
    **kwargs: object,
) -> pd.DataFrame:
    """Embed every distinct file of ``manifest`` and write ``files.parquet`` and the vectors.

    Returns:
        The file table (``sha256``, ``path``, ``ok``) in vector order.
    """
    files = manifest.drop_duplicates("sha256")[["sha256", "path"]].reset_index(drop=True)
    if limit:
        files = files.iloc[:limit]
    t0 = time.time()
    vectors, ok = embed_files([ROOT / p for p in files["path"]], names, **kwargs)
    files["ok"] = ok
    store.mkdir(parents=True, exist_ok=True)
    files.to_parquet(store / "files.parquet", index=False)
    for name, arr in vectors.items():
        np.save(store / f"{name}.npy", arr)
    meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "image_size": IMAGE_SIZE, "min_bytes": images.MIN_BYTES, "n_files": len(files),
        "n_failed": int((~ok).sum()), "seconds": round(time.time() - t0),
        "backbones": {n: {"hub_id": BACKBONES[n].hub_id, "revision": model_revision(n),
                          "dim": int(vectors[n].shape[1])} for n in names},
    }  # fmt: skip
    (store / "meta.json").write_text(json.dumps(meta, indent=2))
    return files


def write_listing_vectors(
    manifest: pd.DataFrame,
    store: Path = images.STORE,
    names: Sequence[str] = tuple(BACKBONES),
    path: Path = images.LISTING_FILE,
) -> pd.DataFrame:
    """Mean photo vector per listing and backbone (``listing_id``, ``model``, ``dim``,
    ``n_images``, ``vector``), the exchange format of ``docs/BILDATEN.md``."""
    ids = pd.Index(manifest["listing_id"].unique())
    parts = []
    for name in names:
        files, vectors = images.load_store(name, store)
        mat, counts = images.listing_vectors(manifest, files, vectors, ids)
        has = counts > 0
        parts.append(pd.DataFrame({"listing_id": ids[has], "model": BACKBONES[name].hub_id,
                                   "dim": mat.shape[1], "n_images": counts[has],
                                   "vector": list(mat[has])}))  # fmt: skip
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(path, index=False)
    return table


def main() -> None:
    """Embed the photos of the manifest and write the file and listing stores."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="first N distinct files only")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--store", type=Path, default=images.STORE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("PIL").setLevel(logging.WARNING)
    manifest = images.load_manifest()
    logger.info("%d photos, %d distinct files, %d listings", len(manifest),
                manifest["sha256"].nunique(), manifest["listing_id"].nunique())  # fmt: skip
    files = build_store(manifest, args.store, limit=args.limit, batch_size=args.batch_size,
                        num_workers=args.workers)  # fmt: skip
    logger.info("embedded %d files, %d failed", len(files), int((~files["ok"]).sum()))
    if args.limit is None:
        table = write_listing_vectors(manifest, args.store)
        logger.info("wrote %s (%d rows)", images.LISTING_FILE, len(table))


if __name__ == "__main__":
    main()
