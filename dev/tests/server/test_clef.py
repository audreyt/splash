import http.client
import json
import threading
import time
import unittest

from server import clef
from server import server as api

MODEL = "Cloudflare/clef-2"
API_KEY = "test-key"


class FakeWorker:
    def __init__(self):
        self.calls = []

    def is_ready(self):
        return True

    def score(self, record, deadline):
        self.calls.append((record, deadline))
        probabilities = {
            "availability": [0.8, 0.2],
            "priority": [0.3, 0.7],
        }
        return (
            {qid: probabilities[qid] for qid in record["body"]["questions"]},
            17,
        )


class ClefTests(unittest.TestCase):
    def setUp(self):
        self.worker = FakeWorker()
        self.server = api.FrontendServer(
            ("127.0.0.1", 0),
            clef.ClefApp(self.worker),
            api_key=API_KEY,
            webui=False,
        )
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        if headers is None:
            headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body) if isinstance(body, (dict, list)) else body
        connection.request(method, path, payload, headers)
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response.status, json.loads(payload)

    def systemone_body(self, **overrides):
        body = {
            "model": MODEL,
            "state": {"summary": "The package is in stock and ships today."},
            "questions": {
                "availability": {
                    "type": "choice",
                    "criteria": {
                        "zebra": "The package is available.",
                        "ant": "The package is unavailable.",
                    },
                },
                "priority": {
                    "type": "choice",
                    "criteria": {
                        "routine": "The request can wait.",
                        "urgent": "The request needs immediate action.",
                    },
                },
            },
        }
        body.update(overrides)
        return body

    @property
    def authorized_headers(self):
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        }

    def test_systemone_scores_multiple_questions_in_one_worker_call(self):
        body = self.systemone_body()
        started = time.monotonic()

        status, response = self.request(
            "POST", "/v1/systemone", body, self.authorized_headers
        )

        self.assertEqual(status, 200, response)
        self.assertEqual(
            list(response["answers"]["availability"]["probabilities"].items()),
            [("zebra", 0.8), ("ant", 0.2)],
        )
        self.assertEqual(
            list(response["answers"]["priority"]["probabilities"].items()),
            [("routine", 0.3), ("urgent", 0.7)],
        )
        self.assertEqual(response["usage"], {"input_tokens": 17, "output_tokens": 0})
        self.assertEqual(len(self.worker.calls), 1)
        record, deadline = self.worker.calls[0]
        self.assertEqual(record["body"], body)
        self.assertIsInstance(deadline, float)
        self.assertGreater(deadline, started)
        self.assertLess(deadline, time.monotonic() + 3600)

    def test_systemone_requires_api_key(self):
        status, response = self.request("POST", "/v1/systemone", self.systemone_body())

        self.assertEqual(status, 401, response)
        self.assertEqual(self.worker.calls, [])

    def test_chat_completions_is_not_served(self):
        status, response = self.request(
            "POST",
            "/v1/chat/completions",
            {"model": MODEL, "messages": []},
            self.authorized_headers,
        )

        self.assertEqual(status, 404, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_rejects_malformed_questions(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(
                questions={"availability": {"type": "choice", "criteria": []}}
            ),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_rejects_unsupported_media(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(images=[{"type": "image_url"}]),
            self.authorized_headers,
        )

        self.assertEqual(status, 422, response)
        self.assertEqual(self.worker.calls, [])

    def test_systemone_rejects_another_model(self):
        status, response = self.request(
            "POST",
            "/v1/systemone",
            self.systemone_body(model="other/model"),
            self.authorized_headers,
        )

        self.assertEqual(status, 404, response)
        self.assertEqual(self.worker.calls, [])

    def test_models_advertise_clef_2(self):
        status, response = self.request(
            "GET", "/v1/models", headers=self.authorized_headers
        )

        self.assertEqual(status, 200, response)
        self.assertIn(MODEL, [model["id"] for model in response["data"]])
