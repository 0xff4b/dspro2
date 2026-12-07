"""Tests for rentml.quality (description addresses and areas, GWR checks, siblings)."""

import numpy as np
import pandas as pd

from rentml import quality


def test_find_addresses_german_french_italian() -> None:
    text = (
        "Schöne Wohnung an der Bahnhofstrasse 12a in ruhiger Lage. "
        "Appartement situé Chemin des Saules 6, proche du lac. Bella casa in Via Emilio Bossi 30."
    )
    assert quality.find_addresses(text) == [
        ("Bahnhofstrasse", "12a"),
        ("Chemin des Saules", "6"),
        ("Via Emilio Bossi", "30"),
    ]


def test_find_addresses_skips_contacts_parking_measures_and_postcodes() -> None:
    text = (
        "Place de parc 3 disponible. Gartenweg 5 min zum Bahnhof. "
        "Rue de la Tour 1004 Lausanne. Kontakt: Muster Immobilien AG, Seestrasse 7."
    )
    assert quality.find_addresses(text) == []
    assert quality.find_addresses(None) == []


def test_description_addresses_drop_agency_addresses() -> None:
    texts = pd.Series(
        ["Wohnung an der Seestrasse 7.", "Haus an der Seestrasse 7.", "Lage: Feldweg 2."],
        index=[1, 2, 3],
    )
    zips = pd.Series(["8001", "8400", "8001"], index=[1, 2, 3])
    out = quality.description_addresses(texts, zips)
    assert out.tolist() == [[], [], [("Feldweg", "2")]]  # Seestrasse 7 named in two postcodes


def test_description_area_prefers_named_living_area() -> None:
    text = "Terrasse 25 m², Wohnfläche: 112 m². Keller 10 m²."
    assert quality.description_area(text, 4.5) == (112.0, "cue")
    assert quality.description_area("Moderne Wohnung mit 80 m2.", 3.5) == (80.0, "single")


def test_description_area_rejects_ranges_ambiguity_and_implausible_values() -> None:
    assert np.isnan(quality.description_area("Wohnungen von 56-75 m² Wohnfläche.")[0])
    assert np.isnan(quality.description_area("Wohnung 80 m², Studio 30 m².", 3.5)[0])
    assert np.isnan(quality.description_area("Wohnung mit 15 m2.", 4.5)[0])  # 3 m² per room
    assert quality.description_area(None) == (np.nan, None) or np.isnan(
        quality.description_area(None)[0]
    )


def test_gwr_area_check_status_and_fill() -> None:
    dwellings = [[3.0, 70.0, 1.0], [3.0, 74.0, 2.0], [2.0, 50.0, 0.0]]
    assert quality.gwr_area_check(72.0, 3.5, dwellings) == ("match", 72.0)
    assert quality.gwr_area_check(100.0, 3.5, dwellings)[0] == "conflict"
    assert quality.gwr_area_check(np.nan, 3.5, dwellings) == ("none", 72.0)
    assert quality.gwr_area_check(72.0, 5.5, dwellings) == ("none", np.nan) or np.isnan(
        quality.gwr_area_check(72.0, 5.5, dwellings)[1]
    )
    spread = [[3.0, 60.0, 1.0], [3.0, 100.0, 2.0]]
    assert np.isnan(quality.gwr_area_check(np.nan, 3.0, spread)[1])  # 50 % apart: no fill


def test_reconcile_area_fills_corrects_and_flags() -> None:
    df = pd.DataFrame(
        {
            "area": [np.nan, 57.0, 72.0, np.nan, np.nan],
            "area_source": [pd.NA, "listing", "listing", pd.NA, pd.NA],
            "rooms": [3.5, 3.5, 3.5, 3.5, 5.5],
            "property_category": ["apartment", "apartment", "apartment", "apartment", "house"],
        },
        index=[1, 2, 3, 4, 5],
    )
    texts = pd.Series(
        ["Wohnfläche 73 m2", "Wohnfläche: 90 m²", None, None, "Grosszügig, 180 m2."], index=df.index
    )
    dwellings = pd.Series([[[3.0, 72.0, 1.0], [3.0, 90.0, 2.0]]] * 4 + [None], index=df.index)
    out = quality.reconcile_area(df, quality.description_areas(texts, df["rooms"]), dwellings)
    assert out["area"].tolist()[:3] == [73.0, 90.0, 72.0]
    assert out["area_source"].tolist()[:3] == ["description", "corrected", "listing"]
    assert out["area_listed"].iloc[1] == 57.0
    assert out["area_check"].tolist()[1:3] == ["gwr_conflict", "gwr_match"]
    assert np.isnan(out.loc[4, "area"])  # the two GWR flats differ by 25 %: no fill
    assert np.isnan(out.loc[5, "area"])  # house: an unnamed measure is not taken


def test_reconcile_area_gives_houses_no_gwr_area() -> None:
    df = pd.DataFrame(
        {"area": [150.0, 70.0], "area_source": ["gwr", "gwr"], "rooms": [5.5, 3.5],
         "property_category": ["house", "apartment"]},
        index=[1, 2],
    )  # fmt: skip
    texts = pd.Series([None, None], index=df.index)
    dwellings = pd.Series([[[5.0, 150.0, 0.0]], [[3.0, 70.0, 1.0]]], index=df.index)
    out = quality.reconcile_area(df, quality.description_areas(texts, df["rooms"]), dwellings)
    assert np.isnan(out.loc[1, "area"]) and pd.isna(out.loc[1, "area_source"])
    assert out.loc[2, "area"] == 70.0 and out.loc[2, "area_source"] == "gwr"


def test_fill_from_siblings_copies_blocks_and_flags() -> None:
    df = pd.DataFrame(
        {
            "street": [None, "Feldweg", None],
            "street_number": [None, "2", None],
            "address": ["8001 Zürich", "Feldweg 2, 8001 Zürich", "8002 Zürich"],
            "egid": pd.array([pd.NA, 11, pd.NA], dtype="Int64"),
            "oev": [np.nan, 1000.0, np.nan],
            "floor": [np.nan, 2.0, np.nan],
            "has_lift": np.array([1, 0, 0], dtype="int8"),
        },
        index=[5, 9, 7],
    )
    objects = pd.Series(["a", "a", "b"], index=[5, 9, 7])
    out, filled = quality.fill_from_siblings(df, objects, ["egid", "oev"])
    assert out.loc[5, "street_number"] == "2" and out.loc[5, "egid"] == 11
    assert out.loc[5, "oev"] == 1000.0 and out.loc[5, "floor"] == 2.0
    assert out.loc[9, "has_lift"] == 1 and out.loc[7, "has_lift"] == 0
    assert pd.isna(out.loc[7, "egid"]) and out.index.tolist() == [5, 9, 7]
    assert filled["egid"] == 1


def test_text_conflicts() -> None:
    df = pd.DataFrame({"rooms": [3.5, 2.0], "floor": [1.0, np.nan], "has_lift": [1, 1]})
    attr = pd.DataFrame(
        {"attr_rooms": [4.5, 2.5], "attr_floor": [2.0, 1.0], "attr_has_lift": [0.0, np.nan]}
    )
    out = quality.text_conflicts(df, attr)
    assert out["rooms_text_conflict"].tolist() == [True, False]
    assert out["floor_text_conflict"].tolist() == [True, False]
    assert out["lift_text_conflict"].tolist() == [True, False]


def test_short_stay_mask_strong_cues_and_furnished_all_in() -> None:
    texts = pd.Series(
        {
            1: "Available from 1 night up to 3 months by inquiry through website.",
            2: "Willkommen bei CITY STAY – pro Monat für einen Aufenthalt über 91 Nächte.",
            3: "Möbliertes Studio, inklusive Nebenkosten, Strom und WLAN.",
            4: "Möblierte Business Apartments in Zug.",
            5: "Helle 3.5-Zimmer-Wohnung, Nebenkosten akonto CHF 200.",
            6: "Unmöbliert, inklusive Nebenkosten pauschal.",
            7: "Appartement meublé, séjour de courte durée possible.",
            8: None,
            9: "La zona notte comprende due camere da letto.",
            10: "Eignet sich auch als Business-Apartment oder Firmenwohnung.",
            11: "Prezzo per notte su richiesta, minimo 7 notti.",
            12: "Erstwohnung: KEINE KURZZEITVERMIETUNG. Nicht für Kurzzeitvermietung.",
            13: "Befristete Zwischennutzung bis 31.05.2027.",
        }
    )
    flags = quality.short_stay_mask(texts)
    assert flags.name == "short_stay"
    expected = {
        1: True,
        2: True,
        3: True,
        4: True,
        5: False,
        6: False,
        7: True,
        8: False,
        9: False,
        10: False,
        11: True,
        12: False,
        13: False,
    }
    assert flags.to_dict() == expected
