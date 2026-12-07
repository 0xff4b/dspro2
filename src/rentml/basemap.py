"""Topographic base layers for maps of Switzerland: all lakes, glaciers and a relief shading.

The BFS generalised boundaries used before contain only the 22 lakes of 5 km² and more, so lakes
such as the Lej da Segl, Pfäffikersee or Lauerzersee were drawn as land. swisstopo swissTLMRegio
(OGD) has every lake and reservoir from 1 ha, the glaciers and the national territory. The relief
shading comes from swissALTIRegio (10 m terrain model, OGD), read at map resolution through the
overviews of its cloud-optimised GeoTIFF, so the 10 GB file is never downloaded. Everything is
in LV95 (EPSG:2056) and cached under ``data/external/basemap``.
"""

import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from matplotlib.axes import Axes
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from shapely.geometry.base import BaseGeometry

from rentml.config import EXTERNAL, download
from rentml.geo import LV95

logger = logging.getLogger(__name__)

BASEMAP_DIR = EXTERNAL / "basemap"
TLMREGIO_VERSION = "2026"
TLMREGIO_URL = (
    "https://data.geo.admin.ch/ch.swisstopo.swisstlmregio/swisstlmregio_{v}/"
    "swisstlmregio_{v}_2056.gpkg.zip"
)
TLMREGIO_PRODUCT = "swissTLMRegio_Product_LV95.gpkg"
TLMREGIO_BOUNDARIES = "swissTLMRegio_BOUNDARIES_LV95.gpkg"
ALTIREGIO_URL = (
    "https://data.geo.admin.ch/ch.swisstopo.swissaltiregio/swissaltiregio/"
    "swissaltiregio_2056_5728.tif"
)
MIN_LAKE_KM2 = 0.1  # 10 ha: about 300 m across, still visible on a map of Switzerland
RELIEF_RESOLUTION_M = 100.0
LAKE_NAME_TYPES = ("GSee", "KSee", "Stausee")  # name polygons of large and small lakes, reservoirs
GLACIER_COLOR = "#F4F7FA"
GLACIER_EDGE = "#C9D6E2"
GLACIER_ZORDER = 2.4  # between the relief and the lakes (rentml.maps.LAKE_ZORDER = 2.5)
RELIEF_ZORDER = 2.3  # above the choropleth and its borders
RELIEF_ALPHA = 0.35  # darkness of a fully shaded slope; flat land stays unchanged


@dataclass(frozen=True)
class Relief:
    """Hillshade in [0, 1] (NaN outside Switzerland) and its extent (left, right, bottom, top)."""

    shade: np.ndarray
    extent: tuple[float, float, float, float]
    altitude_deg: float = 45.0


@dataclass(frozen=True)
class Basemap:
    """Lakes, glaciers and relief for matplotlib maps in LV95 (see :func:`plot_basemap`)."""

    lakes: gpd.GeoDataFrame
    glaciers: gpd.GeoDataFrame
    relief: Relief | None = None


def download_tlmregio(
    dest_dir: Path = BASEMAP_DIR, version: str = TLMREGIO_VERSION
) -> tuple[Path, Path]:
    """Download swissTLMRegio (GeoPackage, ~170 MB) once and extract product and boundaries.

    Returns:
        Paths of the product GeoPackage (lakes, land cover, names) and of the boundaries.
    """
    archive = download(TLMREGIO_URL.format(v=version), dest_dir / f"swisstlmregio_{version}.zip")
    paths = (dest_dir / TLMREGIO_PRODUCT, dest_dir / TLMREGIO_BOUNDARIES)
    if not all(p.is_file() for p in paths):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if Path(member).name in (TLMREGIO_PRODUCT, TLMREGIO_BOUNDARIES):
                    (dest_dir / Path(member).name).write_bytes(zf.read(member))
    return paths


def switzerland(boundaries: Path) -> BaseGeometry:
    """National territory of Switzerland (lakes included) from swissTLMRegio boundaries."""
    land = gpd.read_file(boundaries, layer="swisstlmregio_landesgebiet").to_crs(LV95)
    return land.loc[land["icc"].eq("CH"), "geometry"].force_2d().union_all()


def load_tlm_lakes(
    product: Path, boundaries: Path, min_km2: float = MIN_LAKE_KM2
) -> gpd.GeoDataFrame:
    """All lakes and reservoirs of at least ``min_km2`` that touch Switzerland, as whole lakes.

    Lakes on the border (Geneva, Constance, Maggiore, Lugano) keep their foreign part, so the
    shores are drawn correctly. Names come from the swisstopo name polygons.

    Returns:
        ``name`` (may be missing), ``kind`` ("See" or "Stausee"), ``area_km2``, LV95 geometry.
    """
    lakes = gpd.read_file(product, layer="tlmregio_hydrography_lake").to_crs(LV95)
    lakes = gpd.GeoDataFrame(
        {"kind": lakes["objval"], "area_km2": lakes.area / 1e6},
        geometry=lakes.geometry.force_2d(), crs=LV95,
    )  # fmt: skip
    lakes = lakes[(lakes["area_km2"] >= min_km2) & lakes.intersects(switzerland(boundaries))]
    names = gpd.read_file(product, layer="tlmregio_names_namedlocation_ply").to_crs(LV95)
    names = names.loc[names["objval"].isin(LAKE_NAME_TYPES), ["namn1", "geometry"]]
    points = gpd.GeoDataFrame(geometry=lakes.representative_point(), crs=LV95)
    hits = gpd.sjoin(points, names, predicate="within", how="left")
    lakes["name"] = hits.groupby(level=0)["namn1"].first().reindex(lakes.index)
    out = lakes[["name", "kind", "area_km2", "geometry"]].sort_values("area_km2", ascending=False)
    return out.reset_index(drop=True)


def load_glaciers(product: Path, boundaries: Path) -> gpd.GeoDataFrame:
    """Glacier polygons of the swissTLMRegio land cover that touch Switzerland (LV95)."""
    cover = gpd.read_file(product, layer="tlmregio_landcover_landcover").to_crs(LV95)
    glaciers = cover.loc[cover["objval"].eq("Gletscher"), ["geometry"]]
    glaciers = glaciers.set_geometry(glaciers.geometry.force_2d())
    return glaciers[glaciers.intersects(switzerland(boundaries))].reset_index(drop=True)


def hillshade(
    z: np.ndarray, cell_m: float, azimuth_deg: float = 315.0, altitude_deg: float = 45.0,
    z_factor: float = 1.5,
) -> np.ndarray:  # fmt: skip
    """Lambertian hillshade of a north-up elevation grid (row 0 = north), values in [0, 1].

    Flat terrain gets ``sin(altitude)``; slopes facing the light (north-west by default) are
    brighter, slopes facing away darker. ``z_factor`` exaggerates the relief for small maps.
    """
    dz_drow, dz_dcol = np.gradient(z.astype(float) * z_factor, cell_m)
    dz_east, dz_north = dz_dcol, -dz_drow  # rows run southwards
    az, alt = np.radians(azimuth_deg), np.radians(altitude_deg)
    light = np.array([np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)])
    norm = np.sqrt(dz_east**2 + dz_north**2 + 1.0)
    shade = (-dz_east * light[0] - dz_north * light[1] + light[2]) / norm
    return np.clip(shade, 0.0, 1.0)


def load_relief(
    boundaries: Path, dest_dir: Path = BASEMAP_DIR, resolution_m: float = RELIEF_RESOLUTION_M,
    source: str = ALTIREGIO_URL,
) -> Relief:  # fmt: skip
    """Hillshade of Switzerland from swissALTIRegio at ``resolution_m``, cached as GeoTIFF.

    The terrain model is read through ``/vsicurl/`` at the target resolution (GDAL picks the
    matching overview), so only a few MB are transferred. Cells outside Switzerland are NaN.
    """
    cache = dest_dir / f"relief_hillshade_{int(resolution_m)}m.tif"
    if not cache.is_file():
        path = source if Path(source).is_file() else f"/vsicurl/{source}"
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(path) as src:
            scale = resolution_m / src.res[0]
            shape = (round(src.height / scale), round(src.width / scale))
            z = src.read(1, out_shape=shape, resampling=Resampling.average, masked=True)
            z = z.filled(np.nan).astype("float32")
            transform = from_origin(src.bounds.left, src.bounds.top, resolution_m, resolution_m)
        shade = hillshade(np.nan_to_num(z, nan=float(np.nanmin(z))), resolution_m)
        outside = geometry_mask([switzerland(boundaries)], out_shape=shade.shape,
                                transform=transform)  # fmt: skip
        shade = np.where(outside | np.isnan(z), np.nan, shade).astype("float32")
        dest_dir.mkdir(parents=True, exist_ok=True)
        profile = {"driver": "GTiff", "height": shade.shape[0], "width": shade.shape[1],
                   "count": 1, "dtype": "float32", "crs": f"EPSG:{LV95}",
                   "transform": transform, "compress": "deflate", "nodata": np.nan}  # fmt: skip
        with rasterio.open(cache, "w", **profile) as dst:
            dst.write(shade, 1)
        logger.info("Relief cached at %s", cache)
    with rasterio.open(cache) as src:
        b = src.bounds
        return Relief(src.read(1), (b.left, b.right, b.bottom, b.top))


def load_basemap(
    dest_dir: Path = BASEMAP_DIR, min_lake_km2: float = MIN_LAKE_KM2, relief: bool = True
) -> Basemap:
    """Download (once) and load lakes, glaciers and, if ``relief``, the relief shading."""
    product, boundaries = download_tlmregio(dest_dir)
    return Basemap(
        load_tlm_lakes(product, boundaries, min_lake_km2),
        load_glaciers(product, boundaries),
        load_relief(boundaries, dest_dir) if relief else None,
    )


def relief_rgba(relief: Relief, alpha: float = RELIEF_ALPHA) -> np.ndarray:
    """Black RGBA image whose opacity grows with the shadow; flat land and lit slopes are clear."""
    flat = np.sin(np.radians(relief.altitude_deg))
    darkness = np.clip((flat - np.nan_to_num(relief.shade, nan=flat)) / flat, 0.0, 1.0)
    rgba = np.zeros((*relief.shade.shape, 4), dtype="float32")
    rgba[..., 3] = darkness * alpha
    return rgba


def plot_basemap(
    ax: Axes, basemap: Basemap | None, relief_alpha: float = RELIEF_ALPHA, lakes: bool = True
) -> None:
    """Draw relief shading, glaciers and lakes on a matplotlib map in LV95.

    Call it after the choropleth and the border lines; point layers need ``zorder`` above 2.5.
    The axis limits are kept, so lakes beyond the border do not widen the map.
    """
    from rentml.maps import plot_lakes  # maps imports this module for its lake loader

    if basemap is None:
        return
    limits = ax.get_xlim(), ax.get_ylim()
    if basemap.relief is not None:
        ax.imshow(relief_rgba(basemap.relief, relief_alpha), extent=basemap.relief.extent,
                  zorder=RELIEF_ZORDER, interpolation="bilinear")  # fmt: skip
    if not basemap.glaciers.empty:
        basemap.glaciers.plot(ax=ax, color=GLACIER_COLOR, edgecolor=GLACIER_EDGE, linewidth=0.2,
                              alpha=0.85, zorder=GLACIER_ZORDER)  # fmt: skip
    if lakes:
        plot_lakes(ax, basemap.lakes)
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal")
