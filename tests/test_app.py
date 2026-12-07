import json
from dataclasses import asdict, replace

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly
import pytest
from dash import no_update
from shapely.geometry import box

from rentml import app, config, geo, images, maps, models, qoli
from rentml.app_figures import map_figure
from rentml.intervals import (
    CQR,
    MonotoneQuantileLGBM,
    RentModelBundle,
    assign_band,
    fit_band_cutpoints,
    quantile_columns,
)
from rentml.models import make_te_lgbm

E0, N0 = 2_600_000.0, 1_200_000.0
INSIDE = geo.Address("Teststrasse 1, 8000 Aach", E0 + 500, N0 + 500, egid=123)
FEATURES = ["area", "rooms", "area_per_room", "oev"]
TE_COLS = ["re_canton", "re_municipality"]
FAST = {"n_estimators": 40, "learning_rate": 0.1, "min_child_samples": 20}


def _text(component: object) -> str:
    return json.dumps(component, cls=plotly.utils.PlotlyJSONEncoder, ensure_ascii=False)


@pytest.fixture(scope="module")
def layers() -> dict[str, gpd.GeoDataFrame]:
    """Two municipalities (ZH, GE) as one WGS84 layer per level; GE is below MIN_MAP_CELL."""
    units = gpd.GeoDataFrame(
        {
            "municipality_id": [1, 6621],
            "district_id": [101, 2500],
            "canton_id": [1, 25],
            "municipality_name": ["Aach", "Genève"],
            "district_name": ["Nord", "Genève"],
            "canton": ["ZH", "GE"],
            "canton_name": ["Zürich", "Genève"],
            "muni_population": [1000.0, 2000.0],
            "muni_area_km2": [1.0, 1.0],
            "muni_density": [1000.0, 2000.0],
            "lang_region": ["de", "fr"],
            "unit_id": [1, 6621],
            "name": ["Aach", "Genève"],
            "n_objects": [50, 3],
            "chf_per_m2": [25.0, np.nan],
            "rent": [2000.0, np.nan],
        },
        geometry=[box(E0, N0, E0 + 1000, N0 + 1000), box(E0 + 4000, N0, E0 + 5000, N0 + 1000)],
        crs=geo.LV95,
    ).to_crs(geo.WGS84)
    return dict.fromkeys(maps.MAP_LEVELS, units)


@pytest.fixture(scope="module")
def bundle() -> RentModelBundle:
    """A tiny bundle with the real contract: target-encoded keys + monotone quantile models."""
    rng = np.random.default_rng(0)
    n = 1200
    zh = rng.random(n) < 0.6
    raw = pd.DataFrame(
        {
            "area": rng.uniform(30, 150, n),
            "rooms": rng.integers(1, 6, n).astype(float),
            "oev": rng.uniform(0, 100, n),
            "re_canton": np.where(zh, "ZH", "GE"),
            "re_municipality": np.where(zh, "ZH/101/1", "GE/2500/6621"),
            "lang_region": np.where(zh, "de", "fr"),
        }
    )
    raw["area_per_room"] = raw["area"] / raw["rooms"]
    y = 6.0 + 0.01 * raw["area"] + 0.2 * zh + rng.normal(0, 0.1, n)
    pipe = make_te_lgbm(FEATURES, TE_COLS, FAST, monotone_increasing=["area"])
    pipe.fit(raw, y)
    encoder = pipe[:-1]
    X = encoder.transform(raw)
    monotone = [0, 0, 1, 0, 0, 0]
    qmodel = MonotoneQuantileLGBM((0.1, 0.25, 0.5, 0.75, 0.9), FAST, monotone, patience=5)
    qmodel.fit(X, y.to_numpy())
    q_lo, q50, q_hi = quantile_columns(qmodel.predict(X), qmodel.levels_, (0.1, 0.5, 0.9)).T
    cuts = fit_band_cutpoints(q50)
    groups = pd.DataFrame({"lang_region": raw["lang_region"], "band": assign_band(q50, cuts)})
    calibrator = CQR(min_group_size=100).fit(q_lo, q_hi, y.to_numpy(), groups)
    return RentModelBundle(encoder, pipe[-1], qmodel, calibrator, cuts)


@pytest.fixture
def res(bundle: RentModelBundle, layers: dict) -> app.Resources:
    qoli = pd.DataFrame({"qoli": [70.0, 40.0], "transport": [80.0, 30.0]}, index=[1, 6621])
    return app.Resources(bundle, layers, {"min_count": 20}, qoli.rename_axis("municipality_id"))


@pytest.fixture
def payload() -> dict:
    dwellings = [
        geo.Dwelling(1, "101", "EG", 2.5, 61.0),
        geo.Dwelling(2, "201", "1. Stock", None, None),
    ]
    location = geo.LocationData(year_built=1990, apartments=2, oev=50.0, dwellings=dwellings)
    return asdict(location) | {"address": app.encode_address(INSIDE)}


def test_create_app_and_all_pages_render(res: app.Resources) -> None:
    dash_app = app.create_app(res)
    assert "tenant-result.children" in dash_app.callback_map
    assert "..tenant-area.value...tenant-rooms.value.." in dash_app.callback_map
    pages = {path: _text(app.render_page(path, res)) for path in ("/", "/vermieter", "/karte")}
    assert all(f'"tenant-{i}"' in pages["/"] for i in ("address", "dwelling", "rent", "text"))
    assert (
        '"landlord-dwelling"' in pages["/vermieter"] and "landlord-rent" not in pages["/vermieter"]
    )
    assert '"map-level"' in pages["/karte"]


def test_tools_show_notice_without_bundle_but_map_works(layers: dict) -> None:
    res = app.Resources(layers=layers, meta={"min_count": 20})
    assert "Modell nicht geladen" in _text(app.render_page("/mietcheck", res))
    assert '"map-level"' in _text(app.render_page("/karte", res))
    assert "Kartendaten fehlen" in _text(app.render_page("/karte", app.Resources()))


def test_load_resources_without_files(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(app.MODEL_ENV, raising=False)
    res = app.load_resources(tmp_path / "missing.joblib", tmp_path)
    assert res.bundle is None and res.layers is None and res.qoli is None


def test_dwelling_choice_and_prefill(payload: dict) -> None:
    options, hint = app.dwelling_choice(payload)
    assert [o["label"] for o in options] == [
        "EWID 1 · 101 · EG · 2.5 Zi · 61 m²",
        "EWID 2 · 201 · 1. Stock",
    ]
    assert "2 Wohnungen" in hint
    assert app.prefill(0, payload) == (61.0, 2.5)
    assert app.prefill(1, payload) == (no_update, no_update)  # unknown area/rooms stay editable
    assert app.prefill(None, payload) == (no_update, no_update)


def test_building_without_dwellings_keeps_manual_input() -> None:
    options, hint = app.dwelling_choice(asdict(geo.LocationData()))
    assert options == [] and "keine Wohnungen" in hint
    assert app.dwelling_choice(None) == ([], "")


def test_select_address_looks_up_dwellings(res, monkeypatch) -> None:
    calls = []

    def lookup(address: geo.Address, session: object = None) -> geo.LocationData:
        calls.append(address)
        return geo.LocationData(
            year_built=1990, dwellings=[geo.Dwelling(1, "101", "EG", 2.5, 61.0)]
        )

    monkeypatch.setattr(geo, "lookup_location", lookup)
    store, options, _hint = app.select_address(res, app.encode_address(INSIDE))
    assert calls == [INSIDE]
    assert store["dwellings"][0]["area"] == 61.0 and len(options) == 1
    assert store["address"] == app.encode_address(INSIDE)
    assert app.select_address(res, None) == (None, [], "")


def test_prepare_looks_up_again_if_payload_is_stale(res, payload, monkeypatch) -> None:
    other = geo.Address("Teststrasse 2, 8000 Aach", E0 + 400, N0 + 400, egid=124)
    calls = []

    def lookup(address: geo.Address, session: object = None) -> geo.LocationData:
        calls.append(address)
        return geo.LocationData(year_built=2000)

    monkeypatch.setattr(geo, "lookup_location", lookup)
    location, _row = app.prepare(res, app.encode_address(other), payload, 80.0, 3.5)
    assert calls == [other] and location.year_built == 2000
    location, _row = app.prepare(res, app.encode_address(INSIDE), payload, 80.0, 3.5)
    assert calls == [other] and location.dwellings[0].area == 61.0


def test_address_options_keep_selection(res, monkeypatch) -> None:
    other = geo.Address("Andere 2, Bern", E0, N0, None)
    monkeypatch.setattr(geo, "search_addresses", lambda query, session=None: [other])
    selected = app.encode_address(INSIDE)
    options = app.address_options(res, "Ande", selected)
    assert [o["label"] for o in options] == [INSIDE.label, other.label]
    assert app.decode_address(options[1]["value"]) == other


def test_prepare_sets_the_gwr_area_flag(res, payload, monkeypatch) -> None:
    monkeypatch.setattr(geo, "lookup_location", lambda *a, **k: pytest.fail("no lookup needed"))
    address = app.encode_address(INSIDE)
    _loc, typed = app.prepare(res, address, payload, 80.0, 3.5)
    assert typed["area_from_gwr"].iloc[0] == 0.0
    _loc, from_gwr = app.prepare(res, address, payload, 80.0, 3.5, dwelling=0)
    assert from_gwr["area_from_gwr"].iloc[0] == 1.0


def test_build_row_has_admin_units_keys_and_features(layers: dict) -> None:
    location = geo.LocationData(year_built=1990, apartments=4, land_area=200.0, oev=60.0)
    row = app.build_row(INSIDE, location, 80.0, 3.5, layers["municipality"])
    r = row.iloc[0]
    assert (r["municipality_id"], r["canton"], r["lang_region"]) == (1, "ZH", "de")
    assert r["re_municipality"] == "ZH/101/1"
    assert r["area_per_room"] == pytest.approx(80 / 3.5)
    assert r["land_area_per_apartment"] == 50.0 and np.isnan(r["solar"])


def test_build_row_adds_portal_columns_from_details(layers: dict) -> None:
    cols = ["floor", "has_lift", "has_garden"]
    row = app.build_row(
        INSIDE,
        geo.LocationData(),
        80.0,
        3.5,
        layers["municipality"],
        details={"floor": 2.0, "has_lift": 1.0},
        portal_cols=cols,
    )
    assert row["floor"].iloc[0] == 2.0 and row["has_lift"].iloc[0] == 1.0
    assert np.isnan(row["has_garden"].iloc[0])  # not stated stays missing


def test_build_row_rejects_bad_input(layers: dict) -> None:
    units = layers["municipality"]
    with pytest.raises(app.InputError, match="Wohnfläche"):
        app.build_row(INSIDE, geo.LocationData(), 5.0, 2.0, units)
    far = geo.Address("Ausland", E0 + 100_000, N0 + 100_000)
    with pytest.raises(app.InputError, match="keiner Schweizer Gemeinde"):
        app.build_row(far, geo.LocationData(), 80.0, 3.0, units)


def test_tenant_result_shows_verdict_drivers_qoli_and_legal(res, payload, monkeypatch) -> None:
    monkeypatch.setattr(geo, "lookup_location", lambda *a, **k: pytest.fail("no lookup needed"))
    address = app.encode_address(INSIDE)
    out = _text(app.tenant_result(res, address, payload, 80.0, 3.5, 99_999.0, None))
    assert "Über der erwarteten Spanne" in out
    assert "am stärksten beeinflusst" in out and "Lebensqualität der Gemeinde: 70" in out
    assert "Schlichtungsbehörde im Kanton ZH" in out and "mieterverband.ch" in out
    low = _text(app.tenant_result(res, address, payload, 80.0, 3.5, 50.0, None))
    assert "Unter der erwarteten Spanne" in low


def test_tenant_and_landlord_show_the_qoli_of_the_location(res, payload, monkeypatch) -> None:
    monkeypatch.setattr(geo, "lookup_location", lambda *a, **k: pytest.fail("no lookup needed"))
    hectares = pd.DataFrame(
        {
            "east": [INSIDE.east + 20],
            "north": [INSIDE.north - 30],
            "qoli": [58.0],
            "transport": [91.0],
            "noise": [22.0],
        }
    )
    res = replace(res, hectares=qoli.HectareLookup(hectares))
    address = app.encode_address(INSIDE)
    out = _text(app.tenant_result(res, address, payload, 80.0, 3.5, 2000.0, None))
    assert "Lebensqualität der Wohnlage: 58" in out and "Gemeinde insgesamt: 70" in out
    assert "ÖV-Anbindung: 91" in out and "Ruhe (Strassen- und Bahnlärm): 22" in out
    landlord = _text(app.landlord_result(res, address, payload, 80.0, 3.5))
    assert "Lebensqualität der Wohnlage: 58" in landlord
    far = replace(res, hectares=qoli.HectareLookup(hectares.assign(east=INSIDE.east + 5_000)))
    out = _text(app.tenant_result(far, address, payload, 80.0, 3.5, 2000.0, None))
    assert "Lebensqualität der Gemeinde: 70" in out  # no inhabited hectare nearby


def test_details_from_form_builds_the_payload() -> None:
    empty = [None] * len(app.DETAIL_FIELDS)
    assert app.details_from_form(None, empty) is None
    assert app.details_from_form("", empty) is None
    boxes = [None] * len(app.DETAIL_FIELDS)
    boxes[0] = ["1"]
    assert app.details_from_form(2, boxes) == {"floor": 2.0, "has_lift": 1.0}
    with pytest.raises(ValueError):
        app.details_from_form(1, boxes[:2])  # one value per field


def test_portal_columns_and_listing_inputs(bundle: RentModelBundle) -> None:
    assert app.has_listing_inputs(bundle) is False and app.portal_columns(bundle) == []
    variant = replace(bundle, metadata={"variant": "portal", "portal_cols": ["floor", "has_lift"]})
    with_variant = replace(bundle, portal_variant=variant)
    assert app.has_listing_inputs(with_variant)
    assert app.portal_columns(with_variant) == ["floor", "has_lift"]


def test_add_photos_is_a_noop_without_a_photo_variant(bundle: RentModelBundle) -> None:
    row = pd.DataFrame([{"area": 80.0}])
    assert app.add_photos(row, ["data:image/jpeg;base64,AAAA"], bundle) is row


def test_add_photos_writes_the_vectors(bundle: RentModelBundle, monkeypatch) -> None:
    variant = replace(bundle, metadata={"variant": "photos", "vector_cols": ["clipv_0", "clipv_1"]})
    res_bundle = replace(bundle, photo_variant=variant)
    monkeypatch.setattr(app, "embed_uploads", lambda _c: {"clipv_": np.array([0.6, 0.8])})
    row = app.add_photos(pd.DataFrame([{"area": 80.0}]), ["data:image/jpeg;base64,AAAA"],
                          res_bundle)  # fmt: skip
    assert row["clipv_0"].iloc[0] == pytest.approx(0.6)
    assert row["clipv_1"].iloc[0] == pytest.approx(0.8)
    assert row["n_images"].iloc[0] == 1.0
    assert row[images.GROUP_COL].iloc[0] == 0.0
    too_many = ["data:image/jpeg;base64,AAAA"] * (app.MAX_PHOTOS + 1)
    with pytest.raises(app.InputError, match="Höchstens"):
        app.add_photos(pd.DataFrame([{"area": 80.0}]), too_many, res_bundle)


def test_tenant_result_reports_input_errors(res, payload) -> None:
    out = _text(app.tenant_result(res, None, payload, 80.0, 3.5, 1500.0, None))
    assert "Keine Schätzung möglich" in out and "Bitte Adresse" in out
    out = _text(app.tenant_result(res, app.encode_address(INSIDE), payload, 80, 3.5, None, None))
    assert "positive Nettomiete" in out


def test_tenant_result_serves_text_variant_with_description(res, payload) -> None:
    text_variant = replace(res.bundle, metadata={"variant": "text"})
    res.bundle = replace(res.bundle, text_variant=text_variant)
    address = app.encode_address(INSIDE)
    desc = "Renovierte Wohnung mit Lift und Balkon, Seesicht, ruhige Lage. Kontakt 079 123 45 67"
    out = _text(app.tenant_result(res, address, payload, 80.0, 3.5, 1800.0, desc))
    assert "Textmodell" in out and "Lift" in out
    short = _text(app.tenant_result(res, address, payload, 80.0, 3.5, 1800.0, "Mit Lift"))
    assert "Textmodell" not in short and "nutzt den Text nicht" in short


def test_tenant_result_with_details_serves_the_portal_variant(res, payload) -> None:
    variant = replace(res.bundle, metadata={"variant": "portal", "portal_cols": ["floor"]})
    res.bundle = replace(res.bundle, portal_variant=variant)
    out = _text(app.tenant_result(res, app.encode_address(INSIDE), payload, 80.0, 3.5, 1800.0,
                                  None, {"floor": 2.0}))  # fmt: skip
    assert "Die Schätzung nutzt die Inserat-Details" in out


def test_tool_page_shows_listing_blocks_only_with_variants(res) -> None:
    plain = _text(app.render_page("/mietcheck", res))
    assert '"tenant-d-floor"' not in plain
    assert "enthält noch keine Inserat-Details" in plain
    variant = replace(res.bundle, metadata={"variant": "portal", "portal_cols": ["floor"]})
    res.bundle = replace(res.bundle, portal_variant=variant)
    page = _text(app.render_page("/mietcheck", res))
    assert '"tenant-d-floor"' in page and '"tenant-d-has_lift"' in page
    assert '"landlord-d-floor"' in _text(app.render_page("/vermieter", res))


def test_attribute_labels_from_extraction_dict() -> None:
    evidence = {"has_lift": "Lift", "view": "Seesicht"}
    found = {"has_lift": True, "has_garden": False, "view": "lake", "parking": "none",
             "renovation_year": 2021, "evidence": evidence}  # fmt: skip
    assert app.attribute_labels(found) == [
        ("Lift", "Lift"),
        ("Seesicht", "Seesicht"),
        ("Renoviert 2021", ""),
    ]
    assert app.attributes_block(None) is None and app.attributes_block("   ") is None


def test_attributes_block_uses_rule_based_extract(monkeypatch) -> None:
    text = pytest.importorskip("rentml.text")
    monkeypatch.setattr(text, "rule_based_extract", lambda s: {"has_lift": True, "evidence": {}})
    assert "Lift" in _text(app.attributes_block("Wohnung mit Lift"))


def test_tenant_result_works_with_a_tail_blend(res, payload) -> None:
    base = res.bundle.point_model
    res.bundle = replace(res.bundle, point_model=models.TailBlend(base, base, 0.0, 0.5))
    out = _text(app.tenant_result(res, app.encode_address(INSIDE), payload, 80.0, 3.5, 1800.0,
                                  None))  # fmt: skip
    assert "Keine Schätzung" not in out and "am stärksten beeinflusst" in out


def test_landlord_result_has_band_and_what_if(res, payload) -> None:
    out = _text(app.landlord_result(res, app.encode_address(INSIDE), payload, 80.0, 3.5))
    assert "Empfohlenes Angebotsband" in out and "What-if: Wohnfläche" in out
    assert "Wohnfläche (m²)" in out and "Ihre Angaben" in out


def test_map_figure_greys_out_small_units(layers: dict) -> None:
    fig = map_figure(layers["canton"], min_count=20)
    grey, values = fig.data
    assert list(grey.locations) == [1, 6621] and list(values.locations) == [1]
    assert "weniger als 20 Inserate" in grey.text[1]


def test_map_figure_draws_lakes_on_top(layers: dict) -> None:
    lakes = gpd.GeoDataFrame(
        {"unit_id": ["lake_0"], "name": ["Vierwaldstättersee"]},
        geometry=[box(E0 + 100, N0 + 100, E0 + 400, N0 + 400)],
        crs=geo.LV95,
    ).to_crs(geo.WGS84)
    fig = map_figure(layers["canton"], min_count=20, lakes=lakes)
    assert len(fig.data) == 3 and list(fig.data[-1].text) == ["Vierwaldstättersee"]
    assert not fig.data[-1].showscale


def test_load_resources_reads_lake_layer(tmp_path, layers: dict, monkeypatch) -> None:
    monkeypatch.delenv(app.MODEL_ENV, raising=False)
    for level, layer in layers.items():
        layer.to_parquet(tmp_path / f"map_{level}.parquet")
    (tmp_path / "map_meta.json").write_text(json.dumps({"min_count": 20}))
    lakes = gpd.GeoDataFrame(
        {"name": ["See"], "area_km2": [1.0]},
        geometry=[box(E0, N0, E0 + 100, N0 + 100)],
        crs=geo.LV95,
    )
    maps.write_lakes_layer(lakes, tmp_path)
    res = app.load_resources(tmp_path / "missing.joblib", tmp_path)
    assert res.layers is not None and list(res.lakes["name"]) == ["See"]


def test_load_resources_reads_comparis_maps_by_default(tmp_path, layers: dict, monkeypatch) -> None:
    monkeypatch.delenv(app.MODEL_ENV, raising=False)
    app_data, map_dir = tmp_path / "app", tmp_path / "app" / "comparis"
    monkeypatch.setattr(app, "APP_DATA", app_data)
    monkeypatch.setattr(app, "APP_MAPS", map_dir)
    map_dir.mkdir(parents=True)
    for level, layer in layers.items():
        layer.to_parquet(map_dir / f"map_{level}.parquet")
    (map_dir / "map_meta.json").write_text(json.dumps({"min_count": 20}))
    pd.DataFrame({"municipality_id": [1], "qoli": [0.5]}).to_parquet(app_data / app.QOLI_FILE)
    res = app.load_resources(tmp_path / "missing.joblib", app_data)
    assert res.layers is not None and res.qoli is not None


def test_app_bundle_is_not_overwritten_by_dspro1_notebook() -> None:
    # dspro2_ml_pipeline.ipynb saves its snapshot model to BUNDLE_PATH.
    assert config.APP_BUNDLE != config.BUNDLE_PATH
    assert config.APP_BUNDLE.name == "rent_bundle_v2.joblib"
