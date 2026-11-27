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
        self.assertEqual(list(requests[0]["response_format"]["schema"]["properties"]), features)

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
