"""Pool the DSPRO1 rentumo.ch snapshot with the Comparis rental objects (exploratory).

The DSPRO1 listings (rentumo.ch, April 2026, :func:`rentml.data.load_listings` with ``"csv"``)
carry no description and only half of them the old DSPRO1 enrichment. To make them comparable
with the Comparis objects they are enriched again with :func:`rentml.enrichment.enrich`, which
needs the address split into street, number, postcode and city (:func:`parse_address`).

Rentumo and Comparis both aggregate the same portals, so a flat can appear in both. Pooled rows
that match a Comparis object (:func:`cross_source_matches`) are dropped; otherwise a test flat
could enter training through its Rentumo copy. In the pooled cross-validation the Rentumo rows
join every training fold and are never validated (:func:`pooled_folds`).
"""

import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from rentml import data
from rentml.models import Folds

SOURCE_FLAG = "is_rentumo"
_ZIP = r"(?:CH-)?(\d{4})"
_NUMBER = re.compile(r"\d+\s?[A-Za-z]?")
_ZIP_PART = re.compile(rf"{_ZIP}(?:\s+(.+))?")
_CITY_ZIP = re.compile(r"(\D+?)\s+(\d{4})")  # "Lausen 4415"
_COUNTRY = {"schweiz", "suisse", "svizzera", "switzerland"}
_INLINE = re.compile(rf"(.*?),?\s*{_ZIP}\s+(\D.*)")
_TRAILING_NUMBER = re.compile(r"(.*?)\s+(\d+\s?[A-Za-z]?)")
_MASK = re.compile(r"\*+")
ADDRESS_COLUMNS = ["street", "street_number", "zip", "city"]
# DSPRO1 values used where the fresh enrichment finds nothing (same layers, April 2026)
FALLBACK = {
    "year_built_gwr": "year_built", "apartments": "apartments", "land_area": "land_area",
    "oev": "oev", "solar": "solar", "population": "population", "elevation": "elevation",
}  # fmt: skip


def _parse_one(text: object) -> tuple[str | None, str | None, str | None, str | None]:
    if not isinstance(text, str) or not text.strip():
        return None, None, None, None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    zip_code = city = number = None
    rest: list[str] = []
    zip_first = False
    for pos, part in enumerate(parts):
        if part.casefold() in _COUNTRY:
            continue
        if zip_code is None and (m := _ZIP_PART.fullmatch(part)):
            zip_code, city, zip_first = m.group(1), m.group(2) or city, zip_first or pos == 0
        elif zip_code is None and pos > 0 and (m := _CITY_ZIP.fullmatch(part)):
            zip_code, city = m.group(2), m.group(1)
        elif number is None and _NUMBER.fullmatch(part):
            number = part.replace(" ", "")
        elif not _MASK.fullmatch(part):
            rest.append(part)
    if zip_code is None and (m := _INLINE.fullmatch(text.strip())):
        return _split_street(m.group(1), number) + (m.group(2), m.group(3).strip())
    if zip_code is None:  # e.g. "Bougy-Villars": a place name, no geocodable address
        return None, number, None, rest[-1] if rest else None
    if zip_first:  # "8044, City, Street, 1"
        city = city or (rest[0] if rest else None)
        street = rest[1] if len(rest) > 1 else None
    else:  # "Street 17, 8630 City" or "Street **, 9200, City"
        street = rest[0] if rest else None
        city = city or (rest[1] if len(rest) > 1 else None)
    return _split_street(street, number) + (zip_code, city)


def _split_street(street: str | None, number: str | None) -> tuple[str | None, str | None]:
    if street is None:
        return None, number
    street = _MASK.sub("", street).strip(" ,")
    if number is None and (m := _TRAILING_NUMBER.fullmatch(street)):
        street, number = m.group(1), m.group(2).replace(" ", "")
    return street or None, number


def parse_address(address: pd.Series) -> pd.DataFrame:
    """Split DSPRO1 address strings into ``street``, ``street_number``, ``zip`` and ``city``.

    The snapshot mixes ``"8044, City, Street, 1"``, ``"Street 17, 8630 City"`` and
    ``"Street **, 9200, City"`` (masked house number). Unparsable parts stay missing.

    Args:
        address: Address strings (missing allowed).

    Returns:
        The four columns as ``string`` dtype, indexed like ``address``.
    """
    rows = [_parse_one(a) for a in address]
    return pd.DataFrame(rows, index=address.index, columns=ADDRESS_COLUMNS).astype("string")


def enrichment_frame(objects: pd.DataFrame) -> pd.DataFrame:
    """The columns :func:`rentml.enrichment.enrich` reads, for DSPRO1 rental objects.

    The snapshot has an address only for the objects DSPRO1 enriched. A coordinate counts as
    precise with a house number or without any address (then it is the listing's map position,
    which DSPRO1 also used for the hectare population); with a masked number (``**``) it may be
    a street point. Floor and category are unknown (flats).

    Args:
        objects: DSPRO1 objects with ``address``, ``east``, ``north`` and ``rooms``.

    Returns:
        ``objects`` plus the address parts, ``coord_precise``, ``floor`` and
        ``property_category``.
    """
    parts = parse_address(objects["address"])
    out = objects.drop(columns=ADDRESS_COLUMNS, errors="ignore").join(parts)
    has_xy = out[["east", "north"]].notna().all(axis=1)
    out["coord_precise"] = has_xy & (out["street_number"].notna() | objects["address"].isna())
    out["floor"] = np.nan
    out["property_category"] = "apartment"
    return out


def harmonise(objects: pd.DataFrame, enriched: pd.DataFrame) -> pd.DataFrame:
    """Replace the DSPRO1 enrichment by the fresh one; keep DSPRO1 values only as a fallback.

    Like :func:`rentml.enrichment.combine`: GWR year (or period midpoint), and an imprecise
    coordinate moves to the matched building. ``rooms_is_integer`` becomes NaN, because DSPRO1
    rounded half rooms (3.5 was stored as 4) and the flag would be wrong for every row.

    Args:
        objects: Output of :func:`enrichment_frame`.
        enriched: :func:`rentml.enrichment.enrich` of ``objects``.

    Returns:
        A copy with the pipeline feature columns, ``egid``, ``enrich_source`` (``fresh`` /
        ``dspro1`` / NA for the year) and :data:`SOURCE_FLAG` = 1.
    """
    out = objects.copy()
    fresh = enriched.reindex(out.index)
    old_year = out["year_built"]
    for new, old in FALLBACK.items():
        target = "year_built" if new == "year_built_gwr" else old
        out[target] = fresh[new].astype(float).fillna(out[old].astype(float))
    out["enrich_source"] = np.select(
        [fresh["year_built_gwr"].notna(), old_year.notna()], ["fresh", "dspro1"], ""
    )
    out["enrich_source"] = out["enrich_source"].replace("", pd.NA).astype("string")
    out["egid"] = fresh["egid"].astype("Int64").fillna(out["egid"])
    move = ~out["coord_precise"].astype(bool) & fresh["bldg_east"].notna()
    out.loc[move, ["east", "north"]] = fresh.loc[move, ["bldg_east", "bldg_north"]].to_numpy()
    out = data.add_engineered_features(out)
    out["rooms_is_integer"] = np.nan
    out[SOURCE_FLAG] = 1.0
    return out


def cross_source_matches(
    pool: pd.DataFrame,
    reference: pd.DataFrame,
    radius_m: float = 30.0,
    area_tol: float = 3.0,
    rooms_tol: float = 0.5,
) -> pd.Series:
    """Reference ``object_id`` of the same flat for each pooled row (NA if none).

    A pair is the same flat if both have the same EGID or lie within ``radius_m``, and the area
    differs by at most ``area_tol`` m² and the rooms by at most ``rooms_tol`` (DSPRO1 rounded
    half rooms). The rent is not compared: it may have changed between the scrapes. The closest
    candidate wins.

    Args:
        pool: Rows to check, with ``east``, ``north``, ``area``, ``rooms`` and ``egid``.
        reference: Rows with the same columns and ``object_id``.
        radius_m: Search radius in metres.
        area_tol: Maximal area difference (m²).
        rooms_tol: Maximal room difference.

    Returns:
        ``object_id`` of the matched reference row, indexed like ``pool`` (``object`` dtype,
        since ids may be strings; NA if no match).
    """
    match = pd.Series(pd.NA, index=pool.index, dtype=object)
    ref = reference.dropna(subset=["east", "north"])
    tree = cKDTree(ref[["east", "north"]].to_numpy())
    ref_area, ref_rooms = ref["area"].to_numpy(float), ref["rooms"].to_numpy(float)
    ref_egid, ref_ids = ref["egid"].astype("Int64").to_numpy(), ref["object_id"].to_numpy()
    by_egid = pd.Series(np.arange(len(ref))).groupby(ref_egid).agg(list)
    for label, row in pool.iterrows():  # ~8k rows, candidates come from the tree / EGID index
        cands: set[int] = set()
        if pd.notna(row["east"]) and pd.notna(row["north"]):
            cands |= set(tree.query_ball_point((row["east"], row["north"]), radius_m))
        if pd.notna(row["egid"]) and row["egid"] in by_egid.index:
            cands |= set(by_egid[row["egid"]])
        best, best_d = None, np.inf
        for c in cands:
            same_area = abs(ref_area[c] - row["area"]) <= area_tol
            same_rooms = np.isnan(row["rooms"]) or abs(ref_rooms[c] - row["rooms"]) <= rooms_tol
            if not (same_area and same_rooms):
                continue
            d = np.hypot(*tree.data[c] - (row["east"], row["north"]))
            d = 0.0 if pd.notna(row["egid"]) and ref_egid[c] == row["egid"] else d
            if d < best_d:
                best, best_d = ref_ids[c], d
        if best is not None:
            match[label] = best
    return match


def pooled_folds(folds: Folds, n_reference: int, n_pool: int) -> Folds:
    """CV folds over ``reference + pool`` rows: pooled rows train in every fold, never validate.

    Args:
        folds: Positional folds over the reference rows.
        n_reference: Number of reference rows (they come first in the stacked frame).
        n_pool: Number of pooled rows appended after them.

    Returns:
        Positional folds over the stacked frame.
    """
    pool_pos = np.arange(n_reference, n_reference + n_pool)
    return [(np.concatenate([np.asarray(tr), pool_pos]), np.asarray(va)) for tr, va in folds]
