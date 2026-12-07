"""Data-quality pass for the Comparis listings: description, GWR dwellings and duplicate siblings.

Three sources fill or check what the portal fields leave open:

- the **description** (raw text, before anonymisation): the building address when the listing has
  no house number (:func:`description_addresses`, validated later against the geo.admin address
  search in :func:`rentml.enrichment.resolve_buildings`) and the living area
  (:func:`description_area`);
- the **GWR dwellings** of the matched building (BFS MADD): a check of the listed area against
  the dwellings with the same number of rooms (:func:`gwr_area_check`);
- the **other listings of the same object** (the same flat on several partner portals):
  :func:`fill_from_siblings`.

:func:`reconcile_area` combines them: a missing area is filled, a listed area that both the GWR and
the description contradict is corrected, every other listed area stays and gets a check label.
Text-only attributes (floor, renovation, lift ...) are not written into the portal columns: they
are the content of the text model, and the model without text (S0) must stay text-free (RQ1).
"""

import re

import numpy as np
import pandas as pd

from rentml.config import AREA_RANGE

# fmt: off
_DE_SUFFIX = (r"(?:strasse|straße|str\.|gasse|weg|platz|allee|rain|halde|matte|ring|steig|hof"
              r"|acker|graben|quai|promenade|stutz|egg|bühl|park|zelg|feld|wiese|berg|bach|au)")
_FR_IT_LEAD = (r"(?:Rue|Ruelle|Avenue|Av\.|Chemin|Ch\.|Route|Rte\.?|Place|Boulevard|Bd\.?|Impasse"
               r"|Allée|Sentier|Quai|Promenade|Via|Viale|Piazza|Vicolo|Strada|Contrada|Salita)")
_NUMBER = r"(?P<number>\d{1,4}\s?[a-zA-Z]?)(?![\d'’.,]\d)"
# A number followed by a unit is a measure ("Weg 5 min", "Via 2 locali"), not a house number.
_NOT_UNIT = (r"(?!\s*(?:m2|m²|qm|min|km|m\b|zimmer|zi\b|pi[eè]ces?|locali|vani|%|chf|fr\.|minut"
             r"|mètres|metri|meter|h\b|uhr|ans\b|jahre|étage|stock|og\b|piano|-?zimmer|\.\d))")
_ADDRESS_RES = [
    re.compile(rf"(?<![\w-])(?P<street>(?:[A-ZÄÖÜ][\w\-äöüéèà]*\.?\s){{0,2}}[A-ZÄÖÜ][\w\-äöüéèà]*"
               rf"{_DE_SUFFIX}){_NOT_UNIT}\s+{_NUMBER}{_NOT_UNIT}\b"),
    re.compile(rf"(?<![\w-])(?P<street>{_FR_IT_LEAD}\s+(?:[\wÀ-ÿ'’\-.]+\s){{0,4}}?"
               rf"[\wÀ-ÿ'’\-.]*[A-Za-zÀ-ÿ]),?\s+{_NUMBER}{_NOT_UNIT}\b"),
]
_PARKING_RE = re.compile(r"^place\s+(?:de\s+(?:parc|parque|stationnement|garage|jeux)|couverte"
                         r"|ext|int|visiteur|moto)|^via\s+(?:email|e-mail|mail)|(?:stell|park|sitz"
                         r"|spiel|arbeits|abstell|velo|garagen|auto)platz$|souterrain$",
                         re.I)
# Contact blocks name the agency's address, not the flat's.
_CONTACT_RE = re.compile(r"kontakt|besichtigung|verwaltung|vermietung|immobilien|treuhand|agence"
                         r"|régie|gérance|bureau|büro|\bag\b|gmbh|sàrl|\bsa\b|tel\b|telefon"
                         r"|\[phone\]|\[email\]|bewerbung|unterlagen|contatt|amministraz", re.I)
CONTACT_WINDOW = 80  # characters before an address that are searched for contact cues
MAX_ADDRESS_CANDIDATES = 3

_AREA_RE = re.compile(r"(?<![\d.,'’])(?P<num>\d{2,3}(?:[.,]\d{1,2})?)\s*(?:m2|m²|qm|sqm|mq"
                      r"|quadratmeter|mètres carrés|metri quadrati)(?![\w²])", re.I)
_AREA_CUE_RE = re.compile(r"wohnfl|wohnungsfl|nettowohnfl|wohnraum|surface habitable|habitable"
                          r"|surface nette|superficie (?:abitabile|abitativa|netta|residenziale)"
                          r"|living (?:space|area)|floor area", re.I)
# Parts of the flat, the plot or other measures (gross, weighted, usable) are no living area.
_AREA_OTHER_RE = re.compile(
    r"garten|garden|terrass|balkon|balcon|loggia|sitzplatz|grundst|parzelle|keller|estrich|hobby"
    r"|bastel|lager|büro|atelier|jardin|cave|terrain|parcelle|giardin|terrazz|cantina|veranda"
    r"|(?:schlaf|wohn|kinder|bade|gäste|arbeits|dach|ess)zimmer|wohn-?/?\s?essbereich|küche|\bbad"
    r"|dusche|chambre|salon|séjour|cuisine|salle|camera|soggiorno|cucina|bagno|bedroom|kitchen"
    r"|bathroom|living room|entrée|r[ée]duit|abstell|waschk|galerie|mezzanine|reduit|garage"
    r"|brutto|bgf|brute|pond[ée]r|ppe|utile|nutzfl|geschossfl|gewerbe|laden|commerc|ufficio", re.I)
_RANGE_BEFORE_RE = re.compile(r"\d\s*(?:m2|m²)?\s*(?:-|–|bis|à|a|to|und|et)\s*$", re.I)
_RANGE_AFTER_RE = re.compile(r"^\s*(?:-|–|bis|à|to)\s*\d", re.I)
# fmt: on
# a sentence end, but not the abbreviation dot of "ca." / "env." before a measure
_CLAUSE_END_RE = re.compile(r"(?<!\bca)(?<!\benv)(?<!\bapprox)\.\s|[;\n()•*]", re.I)
AREA_CONTEXT_BEFORE = 40  # characters of the same clause before a measure
AREA_CONTEXT_AFTER = 25
AREA_PER_ROOM = (10.0, 80.0)  # plausible m² per room of a description area
AREA_SAME_TOL = 0.02  # two mentions within 2 % are the same value
GWR_MATCH_TOL = 0.10  # listed area within 10 % of a GWR dwelling with the same rooms: confirmed
GWR_CONFLICT_TOL = 0.25  # further than 25 % from every such dwelling: contradicted
GWR_FILL_SPREAD = 0.20  # candidates must agree within 20 % to fill a missing area
DESC_CONFLICT_TOL = 0.25  # stated description area further than 25 % from the listed area
AGREE_TOL = 0.10  # description and GWR agree with each other


def _street_ok(street: str) -> bool:
    return not _PARKING_RE.search(street)


def find_addresses(text: str | None) -> list[tuple[str, str]]:
    """Street and house number candidates in a description (German, French, Italian).

    Candidates in contact blocks (agency name, phone, viewing appointments within
    :data:`CONTACT_WINDOW` characters before) and parking spaces ("Place de parc 3") are skipped.

    Args:
        text: Raw description.

    Returns:
        Up to :data:`MAX_ADDRESS_CANDIDATES` distinct ``(street, number)`` pairs in text order.
    """
    if not isinstance(text, str):
        return []
    found: dict[tuple[str, str], int] = {}
    for pattern in _ADDRESS_RES:
        for m in pattern.finditer(text):
            street = " ".join(m["street"].split()).strip(" ,")
            number = m["number"].replace(" ", "").lower()
            # 4-digit numbers are postcodes ("Rue de la Tour 1004 Lausanne")
            if (
                not _street_ok(street)
                or number.startswith("0")
                or len(number.rstrip("abcdefgh")) > 3
            ):
                continue
            if _CONTACT_RE.search(text[max(0, m.start() - CONTACT_WINDOW) : m.start()]):
                continue
            found.setdefault((street, number), m.start())
    ordered = sorted(found, key=found.get)
    return ordered[:MAX_ADDRESS_CANDIDATES]


def description_addresses(texts: pd.Series, zips: pd.Series) -> pd.Series:
    """Address candidates per listing; addresses named in several postcodes are dropped.

    An address that appears in descriptions of listings in two or more postcodes is the address
    of an agency or a show flat, not of the advertised building.

    Args:
        texts: Raw descriptions.
        zips: Postcode of each listing (same index).

    Returns:
        A list of ``(street, number)`` per listing (empty if none).
    """
    cands = texts.map(find_addresses)
    flat = cands.explode().dropna()
    key = flat.map(lambda c: (re.sub(r"\W+", "", c[0].casefold()), c[1]))
    n_zips = (
        pd.Series(zips.reindex(flat.index).to_numpy(), index=key.to_numpy())
        .groupby(level=0)
        .nunique()
    )
    shared = set(n_zips[n_zips > 1].index)
    return cands.map(
        lambda cs: [c for c in cs if (re.sub(r"\W+", "", c[0].casefold()), c[1]) not in shared]
    )


def _area_mentions(text: str) -> list[tuple[float, bool]]:
    out = []
    for m in _AREA_RE.finditer(text):
        before = text[max(0, m.start() - AREA_CONTEXT_BEFORE) : m.start()]
        before = _CLAUSE_END_RE.split(before)[-1]
        after = re.split(r"[.;\n()•*]", text[m.end() : m.end() + AREA_CONTEXT_AFTER])[0]
        if _RANGE_BEFORE_RE.search(before) or _RANGE_AFTER_RE.search(after):
            continue
        if _AREA_OTHER_RE.search(before.split(",")[-1]) or _AREA_OTHER_RE.search(after):
            continue
        value = float(m["num"].replace(",", "."))
        if AREA_RANGE[0] <= value <= AREA_RANGE[1]:
            out.append((value, bool(_AREA_CUE_RE.search(before) or _AREA_CUE_RE.search(after))))
    return out


def _distinct(values: list[float]) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v > out[-1] * (1 + AREA_SAME_TOL):
            out.append(v)
    return out


def description_area(text: str | None, rooms: float = np.nan) -> tuple[float, str | None]:
    """Living area stated in a description.

    A measure counts if it is no part of the flat or plot, no gross or weighted area and no
    range. A value named as living area ("Wohnfläche", "surface habitable", ...) wins; without
    one, a single distinct measure is taken. With known rooms the value must give
    :data:`AREA_PER_ROOM` m² per room.

    Args:
        text: Raw or anonymised description.
        rooms: Listed rooms (NaN if unknown).

    Returns:
        ``(area, kind)`` with kind ``cue`` or ``single``; ``(nan, None)`` if not unique.
    """
    if not isinstance(text, str):
        return np.nan, None
    mentions = _area_mentions(text)
    cued = _distinct([v for v, cue in mentions if cue])
    pick: tuple[float, str] | None = None
    if len(cued) == 1:
        pick = (cued[0], "cue")
    elif not cued and len(values := _distinct([v for v, _ in mentions])) == 1:
        pick = (values[0], "single")
    if pick is None:
        return np.nan, None
    if not np.isnan(rooms) and not AREA_PER_ROOM[0] <= pick[0] / rooms <= AREA_PER_ROOM[1]:
        return np.nan, None
    return pick


def description_areas(texts: pd.Series, rooms: pd.Series) -> pd.DataFrame:
    """:func:`description_area` per listing: ``area_text`` and ``area_text_kind``."""
    pairs = [description_area(t, r) for t, r in zip(texts, rooms.reindex(texts.index), strict=True)]
    return pd.DataFrame(
        {
            "area_text": [a for a, _ in pairs],
            "area_text_kind": pd.Series([k for _, k in pairs], dtype="string").to_numpy(),
        },
        index=texts.index,
    )


def same_room_areas(rooms: float, dwellings: list | None) -> np.ndarray:
    """Areas of the GWR dwellings with the listed room count (GWR counts whole rooms)."""
    if np.isnan(rooms):
        return np.array([])
    known = [d for d in dwellings or [] if d[1] and d[0] is not None]
    return np.array([d[1] for d in known if d[0] == np.floor(rooms)], dtype=float)


def gwr_area_check(area: float, rooms: float, dwellings: list | None) -> tuple[str, float]:
    """Compare a listed area with the GWR dwellings that have the same number of rooms.

    Args:
        area: Listed living area (NaN if missing).
        rooms: Listed rooms.
        dwellings: ``[rooms, area, floor]`` per GWR dwelling of the building.

    Returns:
        ``(status, fill)``: status ``match`` (within :data:`GWR_MATCH_TOL` of a dwelling),
        ``conflict`` (further than :data:`GWR_CONFLICT_TOL` from all), ``near`` (in between),
        ``none`` (no dwelling or no listed area); ``fill`` is the median dwelling area if the
        candidates agree within :data:`GWR_FILL_SPREAD`, else NaN.
    """
    areas = same_room_areas(rooms, dwellings)
    if not len(areas):
        return "none", np.nan
    median = float(np.median(areas))
    fill = median if (areas.max() - areas.min()) / median <= GWR_FILL_SPREAD else np.nan
    if np.isnan(area):
        return "none", fill
    dev = np.abs(areas / area - 1).min()
    status = "match" if dev <= GWR_MATCH_TOL else "conflict" if dev > GWR_CONFLICT_TOL else "near"
    return status, fill


def _close(a: pd.Series, b: pd.Series, tol: float) -> pd.Series:
    return ((a / b - 1).abs() <= tol).fillna(False)


def _row_checks(listed: float, text: float, rooms: float, dwellings: list | None) -> tuple:
    """GWR status and fill of the listed area; is the text area near / in agreement with GWR?"""
    status, fill = gwr_area_check(listed, rooms, dwellings)
    areas = same_room_areas(rooms, dwellings)
    if not len(areas) or np.isnan(text):
        return status, fill, not len(areas), False
    dev = np.abs(areas / text - 1).min()
    return status, fill, bool(dev <= GWR_CONFLICT_TOL), bool(dev <= AGREE_TOL)


def reconcile_area(df: pd.DataFrame, text_area: pd.DataFrame, dwellings: pd.Series) -> pd.DataFrame:
    """Fill, check and (where two sources agree against it) correct the living area.

    Order for a missing area: the description (if a GWR dwelling with the same rooms exists, the
    description must lie within :data:`GWR_CONFLICT_TOL` of one), then for flats the GWR median
    of :func:`gwr_area_check`, then the GWR area already set by :func:`rentml.enrichment.combine`.
    Houses get no GWR area: with listed areas hidden, the GWR area of a house was within 25 % in
    only 57 % of the cases (flats 81 %, description 96 %).
    A listed area is replaced only if the GWR check is ``conflict``, the description names a
    living area (cue) further than :data:`DESC_CONFLICT_TOL` away and that description area lies
    within :data:`AGREE_TOL` of a GWR dwelling with the same rooms.

    Args:
        df: Listings after :func:`rentml.enrichment.combine` (``area``, ``area_source``,
            ``rooms``, ``property_category``); a house takes only a named living area (cue).
        text_area: Output of :func:`description_areas`.
        dwellings: GWR dwellings per listing (list or missing).

    Returns:
        ``area``, ``area_source`` (``listing``/``description``/``gwr``/``corrected``),
        ``area_listed`` (the portal value), ``area_check`` (``gwr_match``, ``gwr_near``,
        ``gwr_conflict``, ``desc_match``, ``desc_conflict``, ``unchecked``).
    """
    listed = df["area"].where(df["area_source"].eq("listing"))
    text = text_area["area_text"].reindex(df.index)
    cue = text_area["area_text_kind"].reindex(df.index).eq("cue").fillna(False)
    rows = [
        _row_checks(a, t, r, d)
        for a, t, r, d in zip(listed, text, df["rooms"], dwellings.reindex(df.index), strict=True)
    ]
    status, gwr_fill, text_ok, agree = (
        pd.Series([row[i] for row in rows], index=df.index) for i in range(4)
    )
    # a single unnamed measure of a house is often the plot or a floor (62 % within 10 %)
    house = df["property_category"].eq("house") if "property_category" in df else False
    house = pd.Series(house, index=df.index, dtype=bool)
    text_ok = text.notna() & text_ok.astype(bool) & (cue | ~house)
    correct = (
        listed.notna() & status.eq("conflict") & cue & agree.astype(bool)
        & ~_close(listed, text, DESC_CONFLICT_TOL)
    )  # fmt: skip
    missing = listed.isna()
    area = listed.mask(correct, text).mask(missing & text_ok, text)
    # GWR areas of houses miss the listed area too often (masked check: 57 % within 25 %)
    gwr_ok = missing & ~house
    area = area.fillna(gwr_fill.astype(float).where(gwr_ok)).fillna(df["area"].where(gwr_ok))
    source = pd.Series("listing", index=df.index, dtype="string")
    source = source.mask(correct, "corrected").mask(missing & text_ok, "description")
    source = source.mask(missing & ~text_ok & area.notna(), "gwr").mask(area.isna(), pd.NA)

    check = pd.Series("unchecked", index=df.index, dtype="string")
    desc_known = listed.notna() & cue
    check = check.mask(desc_known & ~_close(listed, text, DESC_CONFLICT_TOL), "desc_conflict")
    check = check.mask(desc_known & _close(listed, text, AGREE_TOL), "desc_match")
    for value in ("near", "conflict", "match"):  # the GWR check outranks the description
        check = check.mask(listed.notna() & status.eq(value), f"gwr_{value}")
    return pd.DataFrame(
        {"area": area, "area_source": source, "area_listed": listed, "area_check": check},
        index=df.index,
    )


SIBLING_SCALARS = ("floor", "year_built_listed", "renovation_year", "number_of_floors")


def fill_from_siblings(
    df: pd.DataFrame, object_ids: pd.Series, building_cols: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Fill gaps of a listing from the other listings of the same object.

    The address (street, number, address) and the building block (``building_cols``, led by
    ``egid``) are copied as a whole from the first sibling that has them, so the columns stay
    consistent; :data:`SIBLING_SCALARS` are filled one by one; ``has_*``/``is_*`` flags become 1
    if any portal states them.

    Args:
        df: Listings of one analysis (rent or buy) with ``object_id`` given separately.
        object_ids: Object of each listing (same index).
        building_cols: Enrichment columns that belong to the EGID.

    Returns:
        The filled copy and the number of filled values per column.
    """
    out = df.sort_index().copy()
    obj = object_ids.reindex(out.index)
    before = out.notna().sum()
    blocks = {"street_number": ["street", "street_number", "address"], "egid": building_cols}
    for lead, cols in blocks.items():
        cols = [c for c in cols if c in out]
        donor = out[out[lead].notna()].assign(_obj=obj).drop_duplicates("_obj").set_index("_obj")
        need = out[lead].isna() & obj.isin(donor.index)
        if need.any():
            out.loc[need, cols] = donor.loc[obj[need], cols].to_numpy()
    for col in (c for c in SIBLING_SCALARS if c in out):
        out[col] = out[col].fillna(out.groupby(obj)[col].transform("first"))
    for col in (c for c in out if c.startswith(("has_", "is_")) and out[c].dtype.kind in "iuf"):
        out[col] = out.groupby(obj)[col].transform("max").astype(out[col].dtype)
    filled = (out.notna().sum() - before).loc[lambda s: s > 0]
    return out.reindex(df.index), filled


def text_conflicts(df: pd.DataFrame, attr: pd.DataFrame) -> pd.DataFrame:
    """Portal values that the description contradicts (report only, nothing is overwritten).

    Args:
        df: Listings with ``rooms``, ``floor`` and the portal flags ``has_lift``.
        attr: :func:`rentml.text.extract_frame` of the descriptions (``attr_*`` columns).

    Returns:
        Boolean columns ``rooms_text_conflict`` (more than half a room apart),
        ``floor_text_conflict`` and ``lift_text_conflict`` (portal lift, text says none).
    """
    a = attr.reindex(df.index)
    rooms = (df["rooms"] - a["attr_rooms"]).abs() > 0.5
    floor = df["floor"].notna() & a["attr_floor"].notna() & df["floor"].ne(a["attr_floor"])
    lift = df["has_lift"].eq(1) & a["attr_has_lift"].eq(0) if "has_lift" in df else False
    return pd.DataFrame(
        {"rooms_text_conflict": rooms.fillna(False), "floor_text_conflict": floor,
         "lift_text_conflict": lift},
        index=df.index,
    )  # fmt: skip


# Serviced, business and short-stay apartments quote an all-in price per stay (rent, utilities,
# furniture, Wi-Fi, often cleaning): not a net rent of an ordinary tenancy. Found in Cham (ARIV
# Zug, City Stay), where they make up half of the municipality's listings and pass the CHF/m²
# outlier filter. Strong cues suffice; a business apartment or inclusive services count only for
# furnished flats ("suitable as a business apartment" also appears in ordinary listings). The
# Italian "zona notte" is the sleeping area, not a price per night.
_SHORT_STAY_RE = re.compile(
    r"\bserviced[\s-]?apartments?\b|\baparthotel|\bcity\s?stay\b|short[\s-]?stays?"
    r"|kurz(?:zeit|aufenthalt|fristig\w* (?:mieten|vermiet))"
    r"|\b\d+\s+(?:nächte|nights|nuits|notti)\b|\b(?:1|one|eine?r?|une) (?:night|nacht|nuit|notte)\b"
    r"|\bpro nacht\b|\bper night\b|\bpar nuit\b|\b(?:a|per) notte\b(?<!zona notte)"
    r"|séjour(?:s)? (?:de )?courte durée|soggiorni? brevi?",
    re.I,
)
_FURNISHED_RE = re.compile(
    r"(?<!un)(?<!nicht )m(?:ö|oe|o)bliert|(?<!non )meubl[ée]|arredat"
    r"|(?<!un)furnished",
    re.I,
)
_BUSINESS_RE = re.compile(r"\bbusiness[\s-]?apartments?\b", re.I)
# "nicht für Kurzzeitvermietung", "keine Kurzzeitvermietung", "no short stays" exclude the cue.
_NEGATED_RE = re.compile(
    r"\b(?:nicht|keine?|no|not|pas de|non|kein)\W+(?:\w+\W+){0,2}?(?:kurz\w*|short[\s-]?stays?"
    r"|séjours? (?:de )?courte durée)",
    re.I,
)
_ALL_IN_RE = re.compile(
    r"all[\s-]?inclusive|tout compris|tutto incluso|inkl(?:usive|\.)?\s+(?:nebenkosten|strom"
    r"|wlan|internet|reinigung)|(?:wlan|wifi|wi-fi|internet)\W+(?:inkl|inbegriffen|inclus)"
    r"|reinigungsservice|wöchentliche reinigung|weekly cleaning|ménage hebdomadaire",
    re.I,
)


def short_stay_mask(texts: pd.Series) -> pd.Series:
    """Flag serviced, business and short-stay apartments in listing descriptions.

    A listing is flagged by a strong cue (serviced apartment, aparthotel, stays counted in nights,
    short stay) or by a furnished flat that is offered as a business apartment or whose price
    includes utilities, Wi-Fi or cleaning. Such prices are all-in prices per stay, not net rents.

    Args:
        texts: Descriptions (NA counts as no cue).

    Returns:
        Boolean series ``short_stay`` on the index of ``texts``.
    """
    t = texts.fillna("").astype(str).str.replace(_NEGATED_RE, " ", regex=True)
    strong = t.str.contains(_SHORT_STAY_RE)
    extras = t.str.contains(_ALL_IN_RE) | t.str.contains(_BUSINESS_RE)
    return (strong | (t.str.contains(_FURNISHED_RE) & extras)).rename("short_stay")
