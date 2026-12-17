"""End-to-end check of a running RentLens app: pages, address search, both forms and the map.

Usage: ``python3 docker/app/check_deployment.py https://<app-url>`` (standard library only).
"""

import argparse
import json
import re
import sys
import urllib.request

ADDRESS = "Bundesplatz 1 Bern"
FLAT = {"area": 75, "rooms": 3, "dwelling": None, "rent": 2150, "text": ""}
PAGES = ("/", "/mietcheck", "/vermieter", "/karte")
TIMEOUT = 180  # a cold start on Azure loads the model first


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


def check_form(base: str, side: str, state_ids: list[str]) -> str:
    """Search the address, load the building and submit one form; return the result text."""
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
    values = {**FLAT, "address": address, "location": building[f"{side}-location"]["data"]}
    state = [_prop(f"{side}-{key}", "value", values[key]) for key in state_ids]
    for item in state:
        if item["id"] == f"{side}-location":
            item["property"] = "data"
    result = _callback(
        base, f"{side}-result.children", [_prop(f"{side}-submit", "n_clicks", 1)], state
    )
    return _texts(result)


def main() -> None:
    """Run all checks against the given base URL and exit non-zero on the first failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="base URL, e.g. https://rentlens.<env>.azurecontainerapps.io")
    base = parser.parse_args().url.rstrip("/")
    for page in PAGES:
        _get(base, page)
    print(f"Seiten ok: {', '.join(PAGES)}")
    tenant = check_form(
        base, "tenant", ["address", "location", "area", "rooms", "dwelling", "rent", "text"]
    )
    if "CHF" not in tenant:
        sys.exit(f"Mietcheck ohne Schätzung: {tenant[:300]}")
    print(f"Mietcheck ok: {tenant[:160]}")
    landlord = check_form(base, "landlord", ["address", "location", "area", "rooms", "dwelling"])
    if "CHF" not in landlord:
        sys.exit(f"Vermieter ohne Schätzung: {landlord[:300]}")
    print(f"Vermieter ok: {landlord[:160]}")
    figure = _callback(base, "map.figure", [_prop("map-level", "value", "municipality")], [])
    if not figure["map"]["figure"].get("data"):
        sys.exit("Karte ohne Daten")
    print("Karte ok")


if __name__ == "__main__":
    main()
