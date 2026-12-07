"""Municipal tax features from the Swiss Federal Tax Administration (ESTV).

Income is taxed by three levels of government, and they matter differently for a price model:

- **Bund** (direct federal tax): one tariff for the whole country. It is identical in every
  municipality, so it cannot explain price differences between places and is no feature.
- **Kanton**: the cantonal tariff times the cantonal multiplier (*Steuerfuss*), the same for all
  municipalities of a canton.
- **Gemeinde** (with the church tax): the municipal multiplier on the same cantonal simple tax.

Multipliers are not comparable across cantons, because every canton has its own tariff; the
burden in % of gross income is. The ESTV publishes the burden per municipality up to 2018
(cantonal, municipal and church tax together) and the multipliers of the cantonal capitals up to
the current year. :func:`municipal_tax_table` splits the 2018 burden into a cantonal level and the
municipal deviation from it; :func:`load_capital_multipliers` reads the current multipliers.
:func:`tax_levels_2026` moves that split to 2026 with the multipliers of all municipalities
(steuerlandschaft.ch, CC BY 4.0, prepared from the ESTV tax calculator).
"""

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from rentml import evaluation, models
from rentml.config import CANTON_ABBR, N_BOOTSTRAP, download
from rentml.qoli_data import (
    HTTP_HEADERS,
    SOURCES,
    fetch_commune_correspondence,
    load_tax_burden,
    remap_municipalities,
)

MULTIPLIERS_URL = (
    "https://www.estv.admin.ch/dam/de/sd-web/FZNWlk7WvHJA/steuerfuesse-np-1995-2026.xlsx"
)
# feature -> (sheet, column) of the ESTV burden file; income in % of gross income, wealth in ‰
BURDEN_PROFILES: dict[str, tuple[str, int]] = {
    "tax_income_pct": ("Ledig", 80_000),  # single, CHF 80,000 gross labour income
    "tax_family_pct": ("VMK", 150_000),  # married, two children, CHF 150,000
    "tax_wealth_permille": ("VER", 1_000_000),  # married, no children, net wealth CHF 1 M
}
F_TAX_BURDEN = list(BURDEN_PROFILES)
F_TAX_LEVELS = ["tax_income_canton_pct", "tax_income_muni_rel_pct"]
F_TAX_MULTIPLIER = ["canton_multiplier"]
F_TAX_2026 = ["tax_income_canton_pct_2026", "tax_income_muni_rel_pct_2026"]
# CC BY 4.0, cite as "ESTV-Steuerrechner, aufbereitet durch steuerlandschaft.ch"
MUNICIPAL_MULTIPLIERS_URL = "https://steuerlandschaft.ch/data/2026/municipalities.json"
MULTIPLIER_COLS = ["canton_multiplier", "municipal_multiplier", "church_reformed",
                   "church_catholic"]  # fmt: skip
_PLAIN_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_INCOME_ROWS = ("Revenu", "Einkommen")
_WEALTH_ROWS = ("Fortune", "Vermögen")

Folds = Sequence[tuple[np.ndarray, np.ndarray]]


def fetch_multipliers(dest_dir: Path) -> Path:
    """Download the ESTV multipliers of the cantonal capitals (1995 to today) unless cached.

    Args:
        dest_dir: Folder of the cached file.

    Returns:
        Path of the Excel file.
    """
    target = dest_dir / MULTIPLIERS_URL.rsplit("/", 1)[-1]
    return download(MULTIPLIERS_URL, target, headers=HTTP_HEADERS)


def parse_multiplier(value: object) -> float:
    """Read a plain multiple (``1.19``, ``"2,3"``); rates, shares, footnotes and dashes are NaN.

    Entries such as ``"88% 7)"`` or ``"147.5%9)"`` refer to another base (a share of the
    cantonal tax, a rate on the taxable income) and cannot be compared with a multiple.

    Args:
        value: One cell of the ESTV sheet.

    Returns:
        The multiple, or NaN.
    """
    if isinstance(value, bool):
        return np.nan
    if isinstance(value, int | float | np.number):
        return float(value)
    text = str(value).strip()
    return float(text.replace(",", ".")) if _PLAIN_NUMBER.fullmatch(text) else np.nan


def load_capital_multipliers(xlsx: Path, year: int) -> pd.DataFrame:
    """Income-tax multipliers of the 26 cantonal capitals in ``year`` (sheet ``NP <year>``).

    Fribourg and Basel-Landschaft list income and wealth on separate rows; the income row is
    used. Capitals are matched to cantons by the BFS order in which the ESTV lists them.

    Args:
        xlsx: The ESTV file of :func:`fetch_multipliers`.
        year: Tax year.

    Returns:
        One row per canton (index ``canton``): ``capital`` and :data:`MULTIPLIER_COLS`.

    Raises:
        ValueError: If the sheet is missing or does not list 26 capitals.
    """
    sheets = {name.strip(): name for name in pd.ExcelFile(xlsx).sheet_names}
    if f"NP {year}" not in sheets:
        raise ValueError(f"No sheet 'NP {year}' in {xlsx.name}")
    raw = pd.read_excel(xlsx, sheet_name=sheets[f"NP {year}"], header=None)
    raw = raw.reindex(columns=range(6))
    header = (
        raw.iloc[:, 2:]
        .astype("string")
        .apply(lambda col: col.str.contains("Kantonssteuer", na=False))
    )
    body = raw.iloc[int(header.any(axis=1).to_numpy().argmax()) + 1 :]
    label = body[1].astype("string").str.strip()
    notes = label.str.startswith("Anmerkungen").to_numpy(dtype=bool, na_value=False)
    if notes.any():
        body, label = body.iloc[: notes.argmax()], label.iloc[: notes.argmax()]
    values = body[[2, 3, 4, 5]].map(parse_multiplier).set_axis(MULTIPLIER_COLS, axis=1)
    income_next = label.shift(-1).isin(_INCOME_ROWS).to_numpy()
    values[income_next] = values.shift(-1)[income_next]  # the capital takes its income row
    capital = label.notna() & ~label.isin(_INCOME_ROWS + _WEALTH_ROWS)
    if capital.sum() != len(CANTON_ABBR):
        raise ValueError(f"Expected {len(CANTON_ABBR)} capitals in 'NP {year}', "
                         f"found {int(capital.sum())}")  # fmt: skip
    out = values[capital.to_numpy()].astype(float)
    out.insert(0, "capital", label[capital].to_numpy())
    out.index = pd.Index(list(CANTON_ABBR.values()), name="canton")
    return out


def multiplier_change(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Change of the capitals' cantonal plus municipal multiplier between two years.

    The sum assumes that both multiples apply to the same cantonal simple tax, which holds for
    most cantons. A tariff reform does not show up in the multipliers.

    Args:
        old: :func:`load_capital_multipliers` of the earlier year.
        new: The same for the later year.

    Returns:
        Old and new multipliers and ``total_change_pct`` for cantons with plain multiples in
        both years.
    """
    out = pd.DataFrame({
        "capital": new["capital"],
        "canton_old": old["canton_multiplier"], "canton_new": new["canton_multiplier"],
        "municipal_old": old["municipal_multiplier"],
        "municipal_new": new["municipal_multiplier"],
    })  # fmt: skip
    total_old = out["canton_old"] + out["municipal_old"]
    total_new = out["canton_new"] + out["municipal_new"]
    out["total_change_pct"] = 100 * (total_new / total_old - 1)
    return out.dropna(subset=["total_change_pct"])


def fetch_municipal_multipliers(dest_dir: Path) -> Path:
    """Download the 2026 multipliers of all municipalities (steuerlandschaft.ch) unless cached.

    Args:
        dest_dir: Folder of the cached file.

    Returns:
        Path of the JSON file.
    """
    target = dest_dir / "steuerlandschaft_municipalities_2026.json"
    return download(MUNICIPAL_MULTIPLIERS_URL, target, headers=HTTP_HEADERS)


def load_municipal_multipliers(path: Path) -> pd.DataFrame:
    """Income-tax multipliers per municipality from the steuerlandschaft.ch table.

    The file lists the ESTV tax rates (in %) of every municipality. In Valais the municipal
    coefficient applies to a tariff indexed per municipality; dividing it by ``communeIndex``
    ranks the municipalities like the ESTV 2018 burdens (Spearman 0.92, 0.81 without the index,
    -0.35 when multiplied). Church taxes are left out: their base differs between cantons (a
    multiple, a share, or none at all).

    Args:
        path: JSON of :func:`fetch_municipal_multipliers` (``columns`` and ``rows``).

    Returns:
        ``canton``, ``canton_multiplier``, ``municipal_multiplier`` and their sum
        ``total_multiplier`` (all in %) per ``municipality_id`` (BFS number).
    """
    raw = pd.read_json(path, typ="series")
    table = pd.DataFrame(raw["rows"], columns=raw["columns"])
    index = pd.to_numeric(table["communeIndex"], errors="coerce").fillna(1.0)
    out = pd.DataFrame({
        "canton": table["canton"].astype("string").to_numpy(),
        "canton_multiplier": table["incomeCanton"].astype(float).to_numpy(),
        "municipal_multiplier": (table["incomeCity"].astype(float) / index).to_numpy(),
    }, index=pd.Index(table["bfsId"].astype("int64"), name="municipality_id"))  # fmt: skip
    out["total_multiplier"] = out["canton_multiplier"] + out["municipal_multiplier"]
    return out


def tax_levels_2026(
    table: pd.DataFrame, multipliers: pd.DataFrame, change: pd.DataFrame
) -> pd.DataFrame:
    """Cantonal level and municipal deviation of the single-person burden, moved to 2026.

    Within a canton every municipality applies its multiplier to the same simple tax, so the
    burden scales with the total multiplier. The 2026 cantonal level is the 2018 median burden
    times the change of the capital's multipliers (:func:`multiplier_change`, unchanged where it
    is unknown); the municipal deviation is that level times the municipality's total multiplier
    relative to the canton median, minus the level. Tariff reforms since 2018 are not captured.

    Args:
        table: :func:`municipal_tax_table` (2018 burdens, current municipality numbers).
        multipliers: :func:`load_municipal_multipliers`.
        change: :func:`multiplier_change` of 2018 vs 2026.

    Returns:
        :data:`F_TAX_2026` per ``municipality_id`` of ``multipliers``.
    """
    level_2018 = table.groupby("canton")["tax_income_canton_pct"].first()
    factor = (1 + change["total_change_pct"] / 100).reindex(level_2018.index).fillna(1.0)
    level = multipliers["canton"].map(level_2018 * factor).astype(float)
    total = multipliers["total_multiplier"]
    relative = total / total.groupby(multipliers["canton"]).transform("median")
    return pd.DataFrame({
        "tax_income_canton_pct_2026": level,
        "tax_income_muni_rel_pct_2026": level * (relative - 1),
    })  # fmt: skip


def load_tax_levels_2026(external: Path) -> pd.DataFrame:
    """:func:`tax_levels_2026` from the cached sources, downloading what is missing.

    Reads the ESTV 2018 burden and the BFS correspondence from ``external/qoli``, the ESTV
    multipliers and the steuerlandschaft.ch table from ``external/tax``.

    Args:
        external: Folder of the external sources (``rentml.config.EXTERNAL``).

    Returns:
        :data:`F_TAX_2026` per ``municipality_id`` (current BFS number).
    """
    qoli_dir, tax_dir = external / "qoli", external / "tax"
    source = SOURCES["tax"]
    burden = download(source.url, qoli_dir / source.filename, headers=HTTP_HEADERS)
    communes = fetch_commune_correspondence(
        "01-01-2018", "01-01-2026", qoli_dir / "bfs_communes_2018_2026.csv"
    )
    capitals = fetch_multipliers(tax_dir)
    change = multiplier_change(
        load_capital_multipliers(capitals, 2018), load_capital_multipliers(capitals, 2026)
    )
    multipliers = load_municipal_multipliers(fetch_municipal_multipliers(tax_dir))
    return tax_levels_2026(municipal_tax_table(burden, communes), multipliers, change)


def load_burden_cantons(xlsx: Path, profile: str = "Ledig") -> pd.Series:
    """Canton abbreviation per municipality number of the ESTV burden file.

    Args:
        xlsx: ESTV burden file (``statistik-belastung-gden-<year>-de.xlsx``).
        profile: Any household sheet; all list the same municipalities.

    Returns:
        Canton per ``municipality_id`` of the file's year.
    """
    raw = pd.read_excel(xlsx, sheet_name=profile, header=None)
    ids = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    canton = raw.iloc[:, 0].astype("string").str.strip()
    ok = (ids.notna() & canton.isin(list(CANTON_ABBR.values()))).to_numpy()
    index = pd.Index(ids[ok].astype("int64"), name="municipality_id")
    return pd.Series(canton[ok].to_numpy(), index=index, name="canton")


def municipal_tax_table(burden_xlsx: Path, correspondence: pd.DataFrame) -> pd.DataFrame:
    """Tax features per current municipality number from the ESTV burden file.

    The burdens of :data:`BURDEN_PROFILES` move to the current municipality numbers (a merger
    gets the mean of its former parts, the canton of most of them). The single-person income
    burden is split into the cantonal level, the median over the canton's municipalities, and
    the municipal deviation from it, which reflects the municipal and church multipliers.

    Args:
        burden_xlsx: ESTV burden file.
        correspondence: BFS commune correspondence with ``initial_id`` and ``terminal_id``.

    Returns:
        ``canton``, :data:`F_TAX_BURDEN` and :data:`F_TAX_LEVELS` per ``municipality_id``.
    """
    table = pd.DataFrame({
        name: remap_municipalities(load_tax_burden(burden_xlsx, sheet, level), correspondence)
        for name, (sheet, level) in BURDEN_PROFILES.items()
    })  # fmt: skip
    parts = correspondence.merge(load_burden_cantons(burden_xlsx), left_on="initial_id",
                                 right_index=True)  # fmt: skip
    canton = parts.groupby("terminal_id")["canton"].agg(lambda s: s.mode().iloc[0])
    table.insert(0, "canton", canton.reindex(table.index))
    level = table.groupby("canton")["tax_income_pct"].transform("median")
    table["tax_income_canton_pct"] = level
    table["tax_income_muni_rel_pct"] = table["tax_income_pct"] - level
    return table.rename_axis("municipality_id")


def add_tax_features(
    df: pd.DataFrame,
    table: pd.DataFrame,
    capitals: pd.DataFrame | None = None,
    levels_2026: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join the municipal tax features, and optionally the cantonal multiplier, onto listings.

    Args:
        df: Listings with ``municipality_id`` (current BFS number) and ``canton``.
        table: :func:`municipal_tax_table`.
        capitals: :func:`load_capital_multipliers`; adds ``canton_multiplier``.
        levels_2026: :func:`tax_levels_2026`; adds :data:`F_TAX_2026`.

    Returns:
        A copy of ``df`` with the tax columns; municipalities missing in a source get NaN.
    """
    out = df.join(table[F_TAX_BURDEN + F_TAX_LEVELS], on="municipality_id")
    if levels_2026 is not None:
        out = out.join(levels_2026[F_TAX_2026], on="municipality_id")
    if capitals is not None:
        out["canton_multiplier"] = out["canton"].map(capitals["canton_multiplier"]).astype(float)
    return out


def cv_variants(
    make_model: Callable[[list[str]], models.Regressor],
    frame: pd.DataFrame,
    y_log: np.ndarray,
    folds: Folds,
    base_cols: list[str],
    variants: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    """Out-of-fold predictions in CHF for each feature variant on the same folds.

    Args:
        make_model: Builds an unfitted model from the extra feature columns.
        frame: Training rows with ``base_cols`` and all extra columns.
        y_log: Log target.
        folds: Positional ``(train, val)`` index pairs.
        base_cols: Columns of every variant (features and location keys).
        variants: Name -> extra columns.

    Returns:
        Name -> out-of-fold prediction (``exp`` of the log prediction).
    """
    return {
        name: np.exp(models.fit_predict_cv(lambda extra=extra: make_model(extra),
                                           frame[base_cols + extra], y_log, folds))
        for name, extra in variants.items()
    }  # fmt: skip


def variant_summary(
    y: np.ndarray, oof: dict[str, np.ndarray], reference: str, n_boot: int = N_BOOTSTRAP
) -> pd.DataFrame:
    """CV error of each variant and its paired-bootstrap MAE gain over ``reference``.

    Args:
        y: Observed prices.
        oof: Output of :func:`cv_variants`.
        reference: Variant the others are compared with.
        n_boot: Bootstrap resamples.

    Returns:
        ``MAE``, ``MAPE``, ``MdAPE``, ``gain_chf`` (positive = better than the reference), its
        95 % CI, ``p_bootstrap`` and the Holm-corrected ``p_holm`` over the variants.
    """
    rows = {}
    for name, pred in oof.items():
        ape = np.abs(y - pred) / y * 100
        row = {"MAE": float(np.abs(y - pred).mean()), "MAPE": ape.mean(), "MdAPE": np.median(ape)}
        if name != reference:
            cmp = evaluation.paired_bootstrap_mae(y, oof[reference], pred, n_boot=n_boot)
            row |= {"gain_chf": cmp.diff, "ci_low": cmp.ci_low, "ci_high": cmp.ci_high,
                    "p_bootstrap": cmp.p_bootstrap}  # fmt: skip
        rows[name] = row
    table = pd.DataFrame(rows).T
    tested = table["p_bootstrap"].dropna().to_dict() if "p_bootstrap" in table else {}
    if tested:
        table["p_holm"] = evaluation.holm_correction(tested)["p_holm"]
    return table


def average_seeds(oof_by_seed: dict[int, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Geometric mean of each variant's predictions over training seeds (a seed ensemble).

    Args:
        oof_by_seed: Seed -> output of :func:`cv_variants`.

    Returns:
        Name -> averaged prediction.
    """
    runs = list(oof_by_seed.values())
    return {name: np.exp(np.mean([np.log(run[name]) for run in runs], axis=0)) for name in runs[0]}


def seed_gains(
    y: np.ndarray, oof_by_seed: dict[int, dict[str, np.ndarray]], reference: str
) -> pd.DataFrame:
    """MAE gain over ``reference`` per training seed, to see whether a gain survives reseeding.

    Args:
        y: Observed prices.
        oof_by_seed: Seed -> output of :func:`cv_variants`.
        reference: Variant the others are compared with.

    Returns:
        One row per variant (``reference`` included: 0), one column per seed.
    """
    mae = pd.DataFrame({
        seed: {name: float(np.abs(y - pred).mean()) for name, pred in run.items()}
        for seed, run in oof_by_seed.items()
    })  # fmt: skip
    return mae.loc[reference] - mae


def segment_gain(
    y: np.ndarray, reference: np.ndarray, challenger: np.ndarray, segment: pd.Series
) -> pd.DataFrame:
    """MAE of two predictions per segment and the relative gain of the challenger.

    Args:
        y: Observed prices.
        reference: Reference prediction.
        challenger: Challenger prediction.
        segment: Segment label per row (same order as ``y``).

    Returns:
        ``n``, ``MAE_ref``, ``MAE_new`` and ``gain_pct`` per segment.
    """
    err = pd.DataFrame({"MAE_ref": np.abs(y - reference), "MAE_new": np.abs(y - challenger)})
    grouped = err.groupby(segment.to_numpy(), observed=True)
    out = grouped.mean()
    out.insert(0, "n", grouped.size())
    out["gain_pct"] = 100 * (1 - out["MAE_new"] / out["MAE_ref"])
    return out
