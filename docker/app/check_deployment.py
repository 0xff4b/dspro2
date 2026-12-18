"""End-to-end check of a running RentLens app: pages, address search, both forms and the map.

The form fields are read from the app's callback list, so the check also covers bundles with
listing details and photo upload. Standard library only.

Usage: ``python3 docker/app/check_deployment.py https://<app-url> [--details] [--photo]``
"""

import argparse
import base64
import json
import re
import struct
import sys
import urllib.request
import zlib

ADDRESS = "Bundesplatz 1 Bern"
FLAT = {"area": 75, "rooms": 3, "dwelling": None, "rent": 2150, "text": ""}
DETAILS = {"d-floor": 2, "d-has_lift": ["1"], "d-has_balconies": ["1"]}
PAGES = ("/", "/mietcheck", "/vermieter", "/karte")
TIMEOUT = 300  # a cold start loads the model; the first photo loads CLIP and DINOv2


def _get(base: str, path: str) -> bytes:
    with urllib.request.urlopen(f"{base}{path}", timeout=TIMEOUT) as response:
        return response.read()


def _prop(cid: str, prop: str, value: object = None) -> dict[str, object]:
    return {"id": cid, "property": prop, "value": value}


def _callback(base: str, output: str, inputs: list[dict], state: list[dict]) -> dict:
    """Run one Dash callback like the browser does and return its response payload."""
    outputs = [
        {"id": o.split(".")[0], "property": o.split(".")[1]} for o in output.strip(".").split("...")
    ]
    body = {
        "output": output,
        "outputs": outputs[0] if len(outputs) == 1 else outputs,
        "inputs": inputs,
        "state": state,
        "changedPropIds": [f"{inputs[0]['id']}.{inputs[0]['property']}"],
    }
    request = urllib.request.Request(
        f"{base}/_dash-update-component",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)["response"]


def _texts(payload: object) -> str:
    return " ".join(
        re.findall(r'"children":\s*"([^"]{3,})"', json.dumps(payload, ensure_ascii=False))
    )


def test_photo(size: int = 96) -> str:
    """A small RGB gradient as a PNG data URL, built without imaging libraries.

    Args:
        size: Width and height in pixels.

    Returns:
        The image as ``data:image/png;base64,...`` like a browser upload.
    """
    rows = b"".join(
        b"\x00" + bytes(c for x in range(size) for c in (x * 2 % 256, y * 2 % 256, 128))
        for y in range(size)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def check_form(base: str, side: str, extra: dict[str, object]) -> str:
    """Search the address, load the building and submit one form; return the result text.

    Args:
        base: Base URL of the app.
        side: ``tenant`` or ``landlord``.
        extra: Values for optional fields by id suffix (``d-floor``, ``photos``, ...).

    Returns:
        The visible text of the result card.
    """
    hits = _callback(
        base,
        f"{side}-address.options",
        [_prop(f"{side}-address", "search_value", ADDRESS)],
        [_prop(f"{side}-address", "value")],
    )[f"{side}-address"]["options"]
    if not hits:
        raise RuntimeError(f"{side}: no address hit for {ADDRESS!r}")
    address = hits[0]["value"]
    building = _callback(
        base,
        f"..{side}-location.data...{side}-dwelling.options...{side}-dwelling-hint.children..",
        [_prop(f"{side}-address", "value", address)],
        [],
    )
    values = {**FLAT, **extra, "address": address}
    values["location"] = building[f"{side}-location"]["data"]
    deps = json.loads(_get(base, "/_dash-dependencies"))
    spec = next(d for d in deps if d["output"] == f"{side}-result.children")
    state = [
        _prop(s["id"], s["property"], values.get(s["id"].removeprefix(f"{side}-")))
        for s in spec["state"]
    ]
    result = _callback(
        base, f"{side}-result.children", [_prop(f"{side}-submit", "n_clicks", 1)], state
    )
    return _texts(result)


def main() -> None:
    """Run all checks against the given base URL and exit non-zero on the first failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="base URL, e.g. https://rentlens.<env>.azurecontainerapps.io")
    parser.add_argument("--details", action="store_true", help="fill floor, lift and balcony")
    parser.add_argument("--photo", action="store_true", help="upload one generated photo")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    extra: dict[str, object] = dict(DETAILS) if args.details else {}
    if args.photo:
        extra["photos"] = [test_photo()]
    for page in PAGES:
        _get(base, page)
    print(f"Seiten ok: {', '.join(PAGES)}")
    for side, label in (("tenant", "Mietcheck"), ("landlord", "Vermieter")):
        text = check_form(base, side, extra)
        if "CHF" not in text:
            sys.exit(f"{label} ohne Schätzung: {text[:400]}")
        print(f"{label} ok: {text[:400]}")
    figure = _callback(base, "map.figure", [_prop("map-level", "value", "municipality")], [])
    if not figure["map"]["figure"].get("data"):
        sys.exit("Karte ohne Daten")
    print("Karte ok")


if __name__ == "__main__":
    main()
