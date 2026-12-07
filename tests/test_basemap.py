"""Tests for rentml.basemap (synthetic GeoPackages and rasters, no network)."""

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 -- backend must be set first
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from rentml import basemap, maps  # noqa: E402

E0, N0 = 2_600_000.0, 1_200_000.0


def _gpkgs(tmp_path: Path) -> tuple[Path, Path]:
    boundaries = tmp_path / basemap.TLMREGIO_BOUNDARIES
    land = gpd.GeoDataFrame(
        {"icc": ["CH", "FR"]},
        geometry=[box(E0, N0, E0 + 10_000, N0 + 10_000), box(E0 - 20_000, N0, E0, N0 + 10_000)],
        crs=2056,
    )
    land.to_file(boundaries, layer="swisstlmregio_landesgebiet")
    product = tmp_path / basemap.TLMREGIO_PRODUCT
    lakes = gpd.GeoDataFrame(
        {"objval": ["See", "Stausee", "See", "See"]},
        geometry=[
            box(E0 - 1_000, N0 + 1_000, E0 + 1_000, N0 + 2_000),  # border lake, 2 km²
            box(E0 + 5_000, N0 + 5_000, E0 + 5_400, N0 + 5_400),  # reservoir, 0.16 km²
            box(E0 + 7_000, N0 + 7_000, E0 + 7_100, N0 + 7_100),  # pond, 0.01 km²
            box(E0 - 15_000, N0 + 1_000, E0 - 13_000, N0 + 2_000),  # French lake
        ],
        crs=2056,
    )
    lakes.to_file(product, layer="tlmregio_hydrography_lake")
    names = gpd.GeoDataFrame(
        {"objval": ["GSee", "Wald"], "namn1": ["Grenzsee", "Forst"]},
        geometry=[
            box(E0 - 1_100, N0 + 900, E0 + 1_100, N0 + 2_100),
            box(E0, N0, E0 + 9e3, N0 + 9e3),
        ],
        crs=2056,
    )
    names.to_file(product, layer="tlmregio_names_namedlocation_ply")
    cover = gpd.GeoDataFrame(
        {"objval": ["Gletscher", "Wald", "Gletscher"]},
        geometry=[box(E0 + 8_000, N0 + 1_000, E0 + 9_000, N0 + 2_000),
                  box(E0 + 1_000, N0 + 3_000, E0 + 2_000, N0 + 4_000),
                  box(E0 - 9_000, N0 + 1_000, E0 - 8_000, N0 + 2_000)],
        crs=2056,
    )  # fmt: skip
    cover.to_file(product, layer="tlmregio_landcover_landcover")
    return product, boundaries


def test_load_tlm_lakes_keeps_swiss_lakes_whole_and_named(tmp_path: Path) -> None:
    product, boundaries = _gpkgs(tmp_path)
    lakes = basemap.load_tlm_lakes(product, boundaries, min_km2=0.1)
    assert lakes["area_km2"].round(2).tolist() == [2.0, 0.16]  # pond and French lake dropped
    assert lakes["name"].iloc[0] == "Grenzsee" and lakes["name"].isna().iloc[1]
    assert lakes.geometry.iloc[0].bounds[0] == E0 - 1_000  # foreign part of the lake kept
    assert maps.load_lakes(product)["area_km2"].round(2).tolist() == [2.0, 0.16]


def test_load_glaciers_inside_switzerland(tmp_path: Path) -> None:
    glaciers = basemap.load_glaciers(*_gpkgs(tmp_path))
    assert len(glaciers) == 1 and glaciers.geometry.iloc[0].bounds[0] == E0 + 8_000


def test_hillshade_lights_slopes_facing_the_light() -> None:
    flat = basemap.hillshade(np.zeros((5, 5)), 100.0)
    assert flat[2, 2] == pytest.approx(np.sin(np.radians(45)))
    east_up = np.tile(np.arange(5.0) * 50, (5, 1))  # rises eastwards: faces west
    north_up = np.tile((np.arange(5.0)[::-1] * 50)[:, None], (1, 5))  # rises northwards
    assert basemap.hillshade(east_up, 100.0)[2, 2] > flat[2, 2]  # north-west light
    assert basemap.hillshade(north_up, 100.0)[2, 2] < flat[2, 2]  # faces south: in shadow


def test_relief_rgba_shadows_only() -> None:
    shade = np.array([[np.sin(np.radians(45)), 0.0, 1.0, np.nan]])
    rgba = basemap.relief_rgba(basemap.Relief(shade, (0, 4, 0, 1)), alpha=0.5)
    np.testing.assert_allclose(rgba[0, :, 3], [0.0, 0.5, 0.0, 0.0], atol=1e-6)
    assert not rgba[..., :3].any()


def test_load_relief_masks_outside_switzerland_and_caches(tmp_path: Path) -> None:
    _, boundaries = _gpkgs(tmp_path)
    dem = tmp_path / "dem.tif"
    z = np.add.outer(np.arange(20.0), np.arange(60.0)) * 10  # 500 m cells, 30 x 10 km
    profile = {
        "driver": "GTiff",
        "height": 20,
        "width": 60,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:2056",
        "transform": from_origin(E0 - 20_000, N0 + 10_000, 500, 500),
    }
    with rasterio.open(dem, "w", **profile) as dst:
        dst.write(z.astype("float32"), 1)
    cache = tmp_path / "cache"
    relief = basemap.load_relief(boundaries, cache, resolution_m=500.0, source=str(dem))
    assert relief.extent == (E0 - 20_000, E0 + 10_000, N0, N0 + 10_000)
    assert any(cache.glob("relief_hillshade_500m.tif"))
    west, east = relief.shade[:, :40], relief.shade[:, 40:]  # France | Switzerland
    assert np.isnan(west).all() and np.isfinite(east).all()
    dem.unlink()  # a second call reads the cache, not the source
    np.testing.assert_array_equal(
        basemap.load_relief(boundaries, cache, 500.0, source=str(dem)).shade, relief.shade
    )


def test_plot_basemap_keeps_axis_limits(tmp_path: Path) -> None:
    product, boundaries = _gpkgs(tmp_path)
    shade = np.full((4, 4), 0.2)
    bm = basemap.Basemap(basemap.load_tlm_lakes(product, boundaries),
                         basemap.load_glaciers(product, boundaries),
                         basemap.Relief(shade, (E0, E0 + 10_000, N0, N0 + 10_000)))  # fmt: skip
    fig, ax = plt.subplots()
    ax.set_xlim(E0, E0 + 10_000)
    ax.set_ylim(N0, N0 + 10_000)
    basemap.plot_basemap(ax, bm)
    assert ax.get_xlim() == (E0, E0 + 10_000) and len(ax.images) == 1
    assert len(ax.collections) == 2  # glaciers and lakes
    basemap.plot_basemap(ax, None)  # no basemap: nothing to draw
    plt.close(fig)
