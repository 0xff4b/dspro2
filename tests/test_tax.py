"""Tests for rentml.tax (synthetic ESTV sheets, no network)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rentml import models, tax
from rentml.config import CANTON_ABBR
from rentml.tax import (
    F_TAX_2026,
    F_TAX_BURDEN,
    F_TAX_LEVELS,
    add_tax_features,
    average_seeds,
    cv_variants,
    load_burden_cantons,
    load_capital_multipliers,
    load_municipal_multipliers,
    load_tax_levels_2026,
    multiplier_change,
    municipal_tax_table,
    parse_multiplier,
    seed_gains,
    segment_gain,
    tax_levels_2026,
    variant_summary,
)

CAPITALS = ["Zürich", "Bern", "Luzern", "Altdorf (UR)", "Schwyz", "Sarnen (OW)", "Stans (NW)",
            "Glarus", "Zug", "Fribourg", "Solothurn", "Basel (BS)", "Liestal (BL)",
            "Schaffhausen", "Herisau (AR)", "Appenzell (AI)", "St. Gallen", "Chur (GR)",
            "Aarau (AG)", "Frauenfeld (TG)", "Bellinzona (TI)", "Lausanne (VD)", "Sion (VS)",
            "Neuchâtel", "Genève", "Delémont (JU)"]  # fmt: skip


def _capital_rows(scale: float = 1.0) -> list[list[object]]:
    rows: list[list[object]] = [
        [None, "Steuerfüsse in den Kantonshauptorten", None, None, None, None],
        [None, "Chefs-lieux cantonaux", "Kantonssteuer 1)", "Gemeindesteuer 1)",
         "Kirchensteuer 1)", None],
        [None, None, "Impôt cantonal 1)", "Impôt communal 1)", "Impôt paroissial 1)", None],
    ]  # fmt: skip
    for i, name in enumerate(CAPITALS):
        if name == "Fribourg":
            rows += [[None, name, None, None, None, None],
                     [None, "Revenu", 0.96, 0.8, 0.09, 0.06],
                     [None, "Fortune", 1.0, 0.8, 0.1, 0.18]]  # fmt: skip
        elif name == "Liestal (BL)":
            rows += [[None, name, None, None, None, None],
                     [None, "Einkommen", "3)", 0.65, "0,55%2)", "6,75%6)"],
                     [None, "Vermögen", "3)", 0.65, "0,05%2)", "6,75%6)"]]  # fmt: skip
        elif name == "Chur (GR)":
            rows.append([None, name, 0.92, "88% 7)", "14.5% 7)", "9% 7)"])
        else:
            rows.append([None, name, scale * (1 + i / 100), "1,2", 0.1, "-"])
    rows += [[None, None, None, None, None, None],
             [None, "Anmerkungen - Notes", None, None, None, None],
             [None, "1)", "In der Regel ...", None, None, None]]  # fmt: skip
    return rows


@pytest.fixture
def multipliers_xlsx(tmp_path: Path) -> Path:
    path = tmp_path / "steuerfuesse.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame(_capital_rows()).to_excel(writer, sheet_name="NP 2026", header=False,
                                               index=False)  # fmt: skip
        pd.DataFrame(_capital_rows(scale=1.1)).to_excel(writer, sheet_name="NP 2018 ",
                                                        header=False, index=False)  # fmt: skip
        pd.DataFrame(_capital_rows()[:10]).to_excel(writer, sheet_name="NP 2007", header=False,
                                                    index=False)  # fmt: skip
    return path


def test_parse_multiplier_keeps_plain_multiples_only() -> None:
    assert parse_multiplier(1.19) == 1.19 and parse_multiplier(2) == 2.0
    assert parse_multiplier(" 2,3 ") == 2.3 and parse_multiplier("0.95") == 0.95
    for value in ("88% 7)", "147.5%9)", "3)", "-", None, True):
        assert np.isnan(parse_multiplier(value))


def test_load_capital_multipliers_reads_income_rows(multipliers_xlsx: Path) -> None:
    caps = load_capital_multipliers(multipliers_xlsx, 2026)
    assert list(caps.index) == list(CANTON_ABBR.values())
    assert caps.loc["ZH", "capital"] == "Zürich"
    assert (
        caps.loc["ZH", "canton_multiplier"] == 1.0 and caps.loc["BE", "municipal_multiplier"] == 1.2
    )
    assert caps.loc["FR", ["canton_multiplier", "municipal_multiplier"]].tolist() == [0.96, 0.8]
    assert (
        np.isnan(caps.loc["BL", "canton_multiplier"])
        and caps.loc["BL", "municipal_multiplier"] == 0.65
    )
    assert np.isnan(caps.loc["GR", "municipal_multiplier"]) and np.isnan(
        caps.loc["ZH", "church_catholic"]
    )
    # sheet names with trailing blanks are found
    assert load_capital_multipliers(multipliers_xlsx, 2018).loc["ZH", "canton_multiplier"] == 1.1


def test_load_capital_multipliers_rejects_missing_or_broken_sheets(multipliers_xlsx: Path) -> None:
    with pytest.raises(ValueError, match="No sheet"):
        load_capital_multipliers(multipliers_xlsx, 1990)
    with pytest.raises(ValueError, match="Expected 26 capitals"):
        load_capital_multipliers(multipliers_xlsx, 2007)


def test_multiplier_change_compares_plain_multiples(multipliers_xlsx: Path) -> None:
    old = load_capital_multipliers(multipliers_xlsx, 2018)
    new = load_capital_multipliers(multipliers_xlsx, 2026)
    change = multiplier_change(old, new)
    assert "BL" not in change.index and "GR" not in change.index  # no plain multiple
    zh = change.loc["ZH"]
    assert zh["total_change_pct"] == pytest.approx(100 * ((1.0 + 1.2) / (1.1 + 1.2) - 1))


def _burden_sheet(levels: list[int], values: dict[int, tuple[str, float]]) -> pd.DataFrame:
    header = ["Kanton / canton", "Gemeindenummer", "Gemeinde", *[None] * len(levels)]
    rows: list[list[object]] = [[None, None, None, *levels], header]
    rows += [[canton, mid, f"G{mid}", value / 2, value] for mid, (canton, value) in values.items()]
    return pd.DataFrame(rows)


@pytest.fixture
def burden_xlsx(tmp_path: Path) -> Path:
    base = {1: ("ZH", 8.0), 2: ("ZH", 10.0), 3: ("ZH", 12.0), 4: ("BE", 14.0), 5: ("BE", 16.0)}
    path = tmp_path / "belastung.xlsx"
    with pd.ExcelWriter(path) as writer:
        for sheet, level in (("Ledig", 80_000), ("VMK", 150_000), ("VER", 1_000_000)):
            sheet_frame = _burden_sheet([level // 2, level], base)
            sheet_frame.to_excel(writer, sheet_name=sheet, header=False, index=False)
    return path


def test_load_burden_cantons_skips_header_rows(burden_xlsx: Path) -> None:
    cantons = load_burden_cantons(burden_xlsx)
    assert cantons.to_dict() == {1: "ZH", 2: "ZH", 3: "ZH", 4: "BE", 5: "BE"}


def test_municipal_tax_table_remaps_and_splits_levels(burden_xlsx: Path) -> None:
    corr = pd.DataFrame({"initial_id": [1, 2, 3, 4, 5], "terminal_id": [10, 10, 3, 4, 5]})
    table = municipal_tax_table(burden_xlsx, corr)
    assert sorted(table.index) == [3, 4, 5, 10]
    assert table.loc[10, "tax_income_pct"] == 9.0  # merger: mean of the former parts
    assert table.loc[10, "canton"] == "ZH"
    assert table.loc[3, "tax_income_canton_pct"] == 10.5  # median of 9 and 12
    assert table["tax_income_muni_rel_pct"].to_dict() == {3: 1.5, 4: -1.0, 5: 1.0, 10: -1.5}
    assert set(F_TAX_BURDEN + F_TAX_LEVELS) <= set(table.columns)


def test_add_tax_features_joins_by_municipality(burden_xlsx: Path, multipliers_xlsx: Path) -> None:
    corr = pd.DataFrame({"initial_id": [1, 2, 3, 4, 5], "terminal_id": [1, 2, 3, 4, 5]})
    table = municipal_tax_table(burden_xlsx, corr)
    caps = load_capital_multipliers(multipliers_xlsx, 2026)
    listings = pd.DataFrame({"municipality_id": [3, 99, 4], "canton": ["ZH", "ZH", "BL"]},
                            index=pd.Index([7, 8, 9], name="listing_id"))  # fmt: skip
    out = add_tax_features(listings, table, caps)
    assert out.index.equals(listings.index)
    assert out.loc[7, "tax_income_pct"] == 12.0 and np.isnan(out.loc[8, "tax_income_pct"])
    assert out.loc[8, "canton_multiplier"] == 1.0 and np.isnan(out.loc[9, "canton_multiplier"])
    assert "canton_multiplier" not in add_tax_features(listings, table)


def test_cv_variants_summary_and_segments() -> None:
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({"area": rng.uniform(30, 150, n), "tax": rng.uniform(5, 15, n),
                          "re_canton": rng.choice(["A", "B"], n)})  # fmt: skip
    y_log = 3 + np.log(frame["area"]) - 0.05 * frame["tax"] + rng.normal(0, 0.02, n)
    folds = [(np.setdiff1d(np.arange(n), va), va) for va in np.array_split(np.arange(n), 4)]
    params = {"n_estimators": 120, "learning_rate": 0.1, "min_child_samples": 10}

    def make_model(extra: list[str]) -> models.Regressor:
        return models.make_te_lgbm(["area", *extra], ["re_canton"], params, ("area",))

    oof = cv_variants(make_model, frame, y_log.to_numpy(), folds, ["area", "re_canton"],
                      {"base": [], "+tax": ["tax"]})  # fmt: skip
    y = np.exp(y_log.to_numpy())
    summary = variant_summary(y, oof, "base", n_boot=200)
    assert np.isnan(summary.loc["base", "gain_chf"]) and np.isnan(summary.loc["base", "p_holm"])
    assert summary.loc["+tax", "gain_chf"] > 0 and summary.loc["+tax", "ci_low"] > 0
    assert summary.loc["+tax", "p_holm"] >= summary.loc["+tax", "p_bootstrap"]
    seg = segment_gain(y, oof["base"], oof["+tax"], frame["re_canton"])
    assert seg["n"].sum() == n and (seg["gain_pct"] > 0).all()
    assert list(variant_summary(y, {"base": oof["base"]}, "base", n_boot=50).columns) == [
        "MAE", "MAPE", "MdAPE"]  # fmt: skip


def test_average_seeds_and_seed_gains() -> None:
    y = np.array([100.0, 200.0, 400.0])
    runs = {
        1: {"base": np.array([110.0, 180.0, 400.0]), "+x": np.array([100.0, 200.0, 440.0])},
        2: {"base": np.array([90.0, 220.0, 400.0]), "+x": np.array([100.0, 200.0, 360.0])},
    }
    mean = average_seeds(runs)
    assert np.allclose(mean["base"], np.sqrt([110.0 * 90.0, 180.0 * 220.0, 400.0 * 400.0]))
    gains = seed_gains(y, runs, "base")
    assert list(gains.columns) == [1, 2] and (gains.loc["base"] == 0).all()
    assert gains.loc["+x", 1] == pytest.approx(10.0 - 40.0 / 3)


def _municipalities_json(tmp_path: Path) -> Path:
    columns = ["id", "bfsId", "name", "canton", "incomeCanton", "incomeCity", "communeIndex"]
    rows = [[1, 261, "Zürich", "ZH", 95, 119, None], [2, 6002, "Brig-Glis", "VS", 100, 100, 1.0],
            [3, 6004, "Eggerberg", "VS", 100, 130, 0.5]]  # fmt: skip
    path = tmp_path / "municipalities.json"
    pd.Series({"meta": {"taxYear": 2026}, "columns": columns, "rows": rows}).to_json(path)
    return path


def test_load_municipal_multipliers_scales_the_valais_index(tmp_path: Path) -> None:
    out = load_municipal_multipliers(_municipalities_json(tmp_path))
    assert out.index.tolist() == [261, 6002, 6004]
    assert out["municipal_multiplier"].tolist() == [119.0, 100.0, 260.0]
    assert out["total_multiplier"].tolist() == [214.0, 200.0, 360.0]
    assert out["canton"].tolist() == ["ZH", "VS", "VS"]


def test_tax_levels_2026_scales_level_and_deviation() -> None:
    table = pd.DataFrame({"canton": ["ZH", "BE"], "tax_income_canton_pct": [10.0, 20.0]},
                         index=[1, 2])  # fmt: skip
    multipliers = pd.DataFrame({
        "canton": ["ZH", "ZH", "ZH", "BE"], "total_multiplier": [200.0, 220.0, 180.0, 300.0],
    }, index=pd.Index([1, 3, 4, 2], name="municipality_id"))  # fmt: skip
    change = pd.DataFrame({"total_change_pct": [-10.0]}, index=["ZH"])  # BE unknown: unchanged
    out = tax_levels_2026(table, multipliers, change)
    assert list(out.columns) == F_TAX_2026
    assert out["tax_income_canton_pct_2026"].to_dict() == pytest.approx({1: 9, 3: 9, 4: 9, 2: 20})
    assert out["tax_income_muni_rel_pct_2026"].to_dict() == pytest.approx(
        {1: 0.0, 3: 0.9, 4: -0.9, 2: 0.0}
    )


def test_add_tax_features_joins_the_2026_levels(burden_xlsx: Path) -> None:
    corr = pd.DataFrame({"initial_id": [1, 2, 3, 4, 5], "terminal_id": [1, 2, 3, 4, 5]})
    table = municipal_tax_table(burden_xlsx, corr)
    levels = pd.DataFrame({F_TAX_2026[0]: [9.0], F_TAX_2026[1]: [0.5]},
                          index=pd.Index([3], name="municipality_id"))  # fmt: skip
    listings = pd.DataFrame({"municipality_id": [3, 4], "canton": ["ZH", "BE"]})
    out = add_tax_features(listings, table, levels_2026=levels)
    assert out.loc[0, F_TAX_2026[1]] == 0.5 and np.isnan(out.loc[1, F_TAX_2026[0]])


def test_load_tax_levels_2026_reads_the_cached_sources(
    tmp_path: Path, burden_xlsx: Path, multipliers_xlsx: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    columns = ["id", "bfsId", "name", "canton", "incomeCanton", "incomeCity", "communeIndex"]
    rows = [[1, i, f"M{i}", "ZH" if i <= 3 else "BE", 100, 100 + 10 * i, None] for i in (1, 3, 4)]
    municipalities = tmp_path / "municipalities.json"
    pd.Series({"columns": columns, "rows": rows}).to_json(municipalities)
    calls: list[Path] = []

    def fake_download(url: str, target: Path, headers: dict | None = None) -> Path:
        calls.append(target)
        return burden_xlsx

    corr = pd.DataFrame({"initial_id": [1, 2, 3, 4, 5], "terminal_id": [1, 1, 3, 4, 5]})
    monkeypatch.setattr(tax, "download", fake_download)
    monkeypatch.setattr(tax, "fetch_commune_correspondence", lambda *args: corr)
    monkeypatch.setattr(tax, "fetch_multipliers", lambda folder: multipliers_xlsx)
    monkeypatch.setattr(tax, "fetch_municipal_multipliers", lambda folder: municipalities)
    out = load_tax_levels_2026(tmp_path)
    assert out.index.tolist() == [1, 3, 4] and list(out.columns) == F_TAX_2026
    assert calls[0].parent == tmp_path / "qoli"
    assert out.loc[4, "tax_income_muni_rel_pct_2026"] == 0.0  # alone in its canton
    assert (
        out.loc[1, "tax_income_muni_rel_pct_2026"] < 0 < out.loc[3, "tax_income_muni_rel_pct_2026"]
    )
