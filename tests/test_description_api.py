"""Dry tests: use fake local completions, never launch a model."""

import json
import unittest
from http.client import HTTPConnection
from threading import Thread

from rentml.description_api import DescriptionAnalyzer, make_server, rentlens_schema


def completion(result: dict, reason: str = "stop") -> dict:
    return {"choices": [{"finish_reason": reason, "message": {"content": json.dumps(result)}}]}


class DescriptionAPITest(unittest.TestCase):
    def start_api(self, complete, fields=None):
        server = make_server(
            ("127.0.0.1", 0), DescriptionAnalyzer(fields or rentlens_schema(), complete)
        )
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        self.addCleanup(connection.close)
        return connection

    def post(self, connection, state, features):
        connection.request(
            "POST",
            "/analyze-desc",
            json.dumps({"state": state, "features": features}),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())

    def test_extracts_only_requested_typed_fields_with_evidence(self):
        requests = []

        def complete(payload):
            requests.append(payload)
            return completion(
                {
                    "rooms": {"value": 3.5, "evidence": "3.5 Zimmer"},
                    "has_lift": {"value": False, "evidence": "ohne Lift"},
                    "floor": {"value": True, "evidence": "3.5 Zimmer"},
                    "view": {"value": "lake", "evidence": "Seesicht"},
                    "parking": {"value": "unknown", "evidence": "Parkplatz"},
                    "has_garden": {"value": True, "evidence": "Garten"},
                }
            )

        connection = self.start_api(complete)
        features = ["rooms", "has_lift", "floor", "view", "parking", "area_sqm"]
        status, result = self.post(
            connection, "3.5 Zimmer ohne Lift, Parkplatz und Garten", features
        )
        self.assertEqual(status, 200)
        self.assertEqual(result, dict.fromkeys(features) | {"rooms": 3.5, "has_lift": False})
        self.assertEqual(
            list(requests[0]["response_format"]["schema"]["properties"]),
            ["has_lift", "floor", "view", "parking"],
        )

    def test_numeric_fields_require_unambiguous_dwelling_measurements(self):
        connection = self.start_api(lambda _: self.fail("Numeric fields should not call the model"))
        cases = [
            ("Appartement de 3,5 pièces, surface habitable : 82 m². Balcon 12 m².", 3.5, 82),
            ("2½ Zimmer, 75 m² Wohnfläche und 12 m² Terrasse", 2.5, 75),
            ("2 bis 3 Zimmer; Balkon 14 m²", None, None),
            ("3 Zimmer oder 4 Zimmer; Wohnfläche 70 m² oder Wohnfläche 95 m²", None, None),
            ("Maison de 4 chambres et terrasse de 35 m²", None, None),
        ]
        for text, rooms, area in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    self.post(connection, text, ["rooms", "area_sqm"]),
                    (200, {"rooms": rooms, "area_sqm": area}),
                )

    def test_rejects_invalid_fields_and_skips_inference_on_empty_requests(self):
        connection = self.start_api(lambda _: self.fail("Called the model"))
        for features in (["bathtub"], ["rooms", "rooms"], [["rooms"]]):
            self.assertEqual(self.post(connection, "Wohnung", features)[0], 400)
        self.assertEqual(self.post(connection, "  ", ["rooms"]), (200, {"rooms": None}))
        self.assertEqual(self.post(connection, "Wohnung", []), (200, {}))

    def test_supports_an_injected_schema_and_reports_incomplete_inference(self):
        connection = self.start_api(
            lambda _: completion({}, "length"), {"custom": {"type": "string"}}
        )
        self.assertEqual(self.post(connection, "Wohnung", ["custom"])[0], 503)
