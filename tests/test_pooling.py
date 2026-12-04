import numpy as np
import pandas as pd
import pytest

from rentml import pooling


def test_parse_address_handles_the_three_snapshot_formats() -> None:
    raw = pd.Series([
        "8044, Gockhausen-Zürich, Rütistrasse, 1",
        "Schellerstrasse 17, 8630 Wetzikon",
        "Chellenweiherweg, **, 9200, Gossau Sg",
        "Winkelriedstrasse 61 6003 Luzern",
        "1030, Bussigny, Rue de Lausanne 52 D, 52D",
        "Chemin du Devin 47C, CH-1012, Lausanne",
        "Hofmattstrasse **, Lausen 4415, Schweiz",
    ])  # fmt: skip
    out = pooling.parse_address(raw)
    expected = [
        ("Rütistrasse", "1", "8044", "Gockhausen-Zürich"),
        ("Schellerstrasse", "17", "8630", "Wetzikon"),
        ("Chellenweiherweg", None, "9200", "Gossau Sg"),
        ("Winkelriedstrasse", "61", "6003", "Luzern"),
        ("Rue de Lausanne 52 D", "52D", "1030", "Bussigny"),
        ("Chemin du Devin", "47C", "1012", "Lausanne"),
        ("Hofmattstrasse", None, "4415", "Lausen"),
    ]
    got = [tuple(None if pd.isna(v) else v for v in row) for row in out.itertuples(index=False)]
    assert got == expected


def test_parse_address_keeps_unparsable_rows_missing() -> None:
    out = pooling.parse_address(pd.Series([None, "", "Bougy-Villars", "8003, Zürich"]))
    assert out.iloc[:3, :3].isna().all().all()
    assert out.loc[2, "city"] == "Bougy-Villars"
    assert out.loc[3, "zip"] == "8003" and out.loc[3, "city"] == "Zürich"
    assert pd.isna(out.loc[3, "street_number"])


def test_enrichment_frame_distrusts_coordinates_of_masked_house_numbers() -> None:
    objects = pd.DataFrame({
        "address": ["Hauptstrasse 3, 8000 Zürich", "Hauptstrasse **, 8000, Zürich", None],
        "east": [2_683_000.0, 2_683_100.0, 2_683_200.0],
        "north": [1_248_000.0, 1_248_100.0, 1_248_200.0], "rooms": [3.0, 2.0, 1.0],
    })  # fmt: skip
    out = pooling.enrichment_frame(objects)
    assert out["coord_precise"].tolist() == [True, False, True]
    assert out["property_category"].eq("apartment").all() and out["floor"].isna().all()


def _objects() -> pd.DataFrame:
    return pd.DataFrame({
        "area": [80.0, 60.0], "rooms": [3.0, 2.0], "price": [2000.0, 1500.0],
        "east": [2_600_000.0, 2_610_000.0], "north": [1_200_000.0, 1_210_000.0],
        "coord_precise": [True, False], "egid": pd.array([11, pd.NA], dtype="Int64"),
        "year_built": [1990.0, 1970.0], "apartments": [6.0, np.nan], "land_area": [300.0, 200.0],
        "oev": [1000.0, 50.0], "solar": [3.0, 2.0], "population": [80.0, 10.0],
        "elevation": [400.0, 600.0], "muni_density": [900.0, 100.0],
        "muni_population": [9000.0, 900.0],
    })  # fmt: skip


def test_harmonise_prefers_fresh_values_and_moves_imprecise_points() -> None:
    enriched = pd.DataFrame({
        "egid": pd.array([pd.NA, 22], dtype="Int64"), "bldg_east": [np.nan, 2_610_050.0],
        "bldg_north": [np.nan, 1_210_050.0], "year_built_gwr": [np.nan, 1985.0],
        "apartments": [np.nan, 4.0], "land_area": [np.nan, 250.0], "oev": [np.nan, 70.0],
        "solar": [np.nan, 4.0], "population": [np.nan, 12.0], "elevation": [np.nan, 610.0],
    })  # fmt: skip
    out = pooling.harmonise(_objects(), enriched)
    assert out["year_built"].tolist() == [1990.0, 1985.0]  # DSPRO1 fallback, then fresh
    assert out["apartments"].tolist() == [6.0, 4.0]
    assert out["enrich_source"].tolist() == ["dspro1", "fresh"]
    assert out["egid"].tolist() == [11, 22]
    assert out.loc[1, "east"] == 2_610_050.0  # imprecise point moved to the building
    assert out["rooms_is_integer"].isna().all() and out[pooling.SOURCE_FLAG].eq(1.0).all()
    assert "area_per_room" in out


def test_cross_source_matches_by_egid_or_distance_with_area_and_rooms() -> None:
    reference = pd.DataFrame({
        "object_id": [100, 200, 300],
        "east": [2_600_000.0, 2_650_000.0, 2_700_000.0],
        "north": [1_200_000.0, 1_250_000.0, 1_100_000.0],
        "area": [80.0, 60.0, 100.0], "rooms": [3.5, 2.0, 4.0],
        "egid": pd.array([1, 2, 3], dtype="Int64"),
    })  # fmt: skip
    pool = pd.DataFrame({
        "east": [2_600_010.0, 2_640_000.0, 2_700_005.0, 2_650_000.0],
        "north": [1_200_010.0, 1_240_000.0, 1_100_000.0, 1_250_000.0],
        "area": [81.0, 60.0, 90.0, 60.0], "rooms": [4.0, 2.0, 4.0, 3.0],
        "egid": pd.array([pd.NA, 2, pd.NA, pd.NA], dtype="Int64"),
    }, index=[10, 11, 12, 13])  # fmt: skip
    out = pooling.cross_source_matches(pool, reference)
    # 10: 14 m away, 3.5 vs rounded 4 rooms; 11: same EGID far away; 12: area differs; 13: rooms
    assert out.tolist() == [100, 200, pd.NA, pd.NA]


def test_pooled_folds_train_on_pool_rows_and_never_validate_them() -> None:
    folds = [(np.array([0, 1]), np.array([2])), (np.array([1, 2]), np.array([0]))]
    out = pooling.pooled_folds(folds, n_reference=3, n_pool=2)
    assert [tr.tolist() for tr, _ in out] == [[0, 1, 3, 4], [1, 2, 3, 4]]
    assert [va.tolist() for _, va in out] == [[2], [0]]


@pytest.mark.parametrize("n_pool", [0, 1])
def test_pooled_folds_without_or_with_one_pool_row(n_pool: int) -> None:
    out = pooling.pooled_folds([(np.array([0]), np.array([1]))], n_reference=2, n_pool=n_pool)
    assert len(out[0][0]) == 1 + n_pool
