"""Conservative numeric extraction for the description service, without ML dependencies."""

import re

_ROOM = re.compile(
    r"(?<![\w.,/’'-])(?P<n>\d{1,2}(?:[.,][05])?)(?P<half>\s?(?:½|1/2))?\s*[-–]?\s*"
    r"(?:zimmer(?:wohnung)?|zi\.?|pi[èe]ces?|pces?|locali|vani|rooms?)\b",
    re.IGNORECASE,
)
_ROOM_RANGE = re.compile(r"\d\s*(?:[-–]|bis|à|to|oder|or)\s*$", re.IGNORECASE)
_STUDIO = re.compile(
    r"\b(?:einzimmerwohnung|monolocale|studio(?!\s+(?:de\s+)?(?:photo|pilates|yoga)))\b",
    re.IGNORECASE,
)
_LIVING = (
    r"(?:nettowohnfl[äa]che|wohnfl[äa]che|wohnraum|surface\s+habitable|"
    r"superficie\s+abitabile|living\s+(?:area|space)|habitable\s+area)"
)
_MEASURE = r"(?P<n>\d{2,3}(?:[.,]\d{1,2})?)\s*(?:m[²2]|qm|sqm|mq)(?!\w)"
_AREA = (
    re.compile(rf"\b{_LIVING}\b\s*[:=]?\s*(?:(?:von|de|di|ca\.?|environ)\s+)*{_MEASURE}", re.I),
    re.compile(rf"(?<![\w.,/’'-]){_MEASURE}\s+(?:(?:de|di|of)\s+)?{_LIVING}\b", re.I),
)


def rooms_in_description(text: str) -> float | None:
    values = set()
    for hit in _ROOM.finditer(text):
        before = text[max(0, hit.start() - 24) : hit.start()]
        if _ROOM_RANGE.search(before):
            return None
        value = float(hit["n"].replace(",", "."))
        if hit["half"]:
            if not value.is_integer():
                return None
            value += 0.5
        if 1 <= value <= 15:
            values.add(value)
    if _STUDIO.search(text):
        values.add(1.0)
    return next(iter(values)) if len(values) == 1 else None


def area_in_description(text: str) -> float | None:
    values = set()
    for pattern in _AREA:
        for hit in pattern.finditer(text):
            before = text[max(0, hit.start() - 24) : hit.start()]
            if _ROOM_RANGE.search(before):
                return None
            value = float(hit["n"].replace(",", "."))
            if 10 <= value <= 500:
                values.add(value)
    return next(iter(values)) if len(values) == 1 else None
