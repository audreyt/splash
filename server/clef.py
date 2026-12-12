"""Bridge between Splash HTTP and a resident, single-request Clef worker."""

import json
import math
import os
import socket
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .dialects import scoring
from .errors import (
    APIError,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from .latency import LatencyMetrics


@contextmanager
def open_worker(args):
    """The child owns its model dependencies. Only JSON records cross the socket."""
    command = [
        args.worker_python,
        "-B",
        "-u",
        "-m",
        "runtime.clef.worker",
        args.checkpoint,
        args.device,
    ]
    channel, peer = socket.socketpair()
    with channel, peer:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            stdin=peer,
            stdout=peer,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"},
        )
        peer.close()
        try:
            with channel.makefile("rb") as replies:
                channel.settimeout(600)
                ready = replies.readline()
                if not ready:
                    raise OSError("Clef worker exited before loading the checkpoint")
                message = json.loads(ready)
                if message.get("ready") is not True:
                    raise OSError(message.get("error", "Clef worker did not start"))
                yield ClefWorker(process, channel, replies)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class ClefWorker:
    def __init__(self, process, channel, replies):
        self.process = process
        self.channel = channel
        self.replies = replies

    def is_ready(self):
        return self.process.poll() is None

    def score(self, record, deadline):
        # One admission slot holds the socket from request through reply.
        self.channel.settimeout(remaining_request_time(deadline))
        try:
            self.channel.sendall(json.dumps(record, allow_nan=False).encode() + b"\n")
            response = json.loads(self.replies.readline())
        except (OSError, ValueError) as error:
            # A late reply can never become the next record's answer.
            self.process.terminate()
            if isinstance(error, TimeoutError):
                raise APIError(
                    504, "Clef request timed out", "request_timeout"
                ) from error
            raise APIError(
                503, "Clef worker disconnected", "engine_unavailable"
            ) from error
        if "error" in response:
            if response.get("status") == 400:
                raise APIError(400, response["error"])
            raise APIError(500, "Clef inference failed", "internal_server_error")
        return response["probabilities"], response["tokens"]


class ClefApp:
    response_model = "Cloudflare/clef-2"
    model_names = (response_model,)
    max_context = 16384
    vision = False
    reasoning = False
    input_modalities = ["text"]
    request_timeout = 900

    def __init__(self, worker):
        self.worker = worker
        self.latencies = LatencyMetrics()
        self.backend = self

    def is_ready(self):
        return self.worker.is_ready()

    def refusal(self):
        if not self.is_ready():
            return APIError(503, "Clef worker unavailable", "engine_unavailable")
        return None

    def request_deadline(self, body, started_at):
        return started_at + self.request_timeout


def post_clef(exchange, body, deadline):
    app = exchange.app
    if body.get("model", app.response_model) != app.response_model:
        raise APIError(404, "model not found", "model_not_found")
    _, specs, details = scoring.validate_systemone(body)
    for key in ("images", "videos"):
        if body.get(key):
            details.append(field_error([key], "Clef serves text and JSON only"))
    if body.get("debias", "none") != "none":
        details.append(field_error(["debias"], "Clef scores all options jointly"))
    if details:
        raise RequestValidationError(details)
    fields = []
    for qid, spec in specs:
        field = asdict(spec)
        if field["instructions"] in (None, ""):
            field["instructions"] = qid
        fields.append((qid, field))
    if exchange.client_disconnected():
        raise ConnectionResetError
    probabilities, tokens = app.worker.score({"body": body, "specs": fields}, deadline)
    answers = {}
    for qid, spec in specs:
        row = probabilities[qid]
        if (
            len(row) != len(spec.labels)
            or not all(0 <= p <= 1 for p in row)
            or not math.isclose(sum(row), 1, abs_tol=1e-5)
        ):
            raise APIError(500, "invalid Clef probabilities", "internal_server_error")
        answers[qid] = scoring.systemone_answer(spec, row)
    exchange.send_json(
        200,
        {
            "model": app.response_model,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        },
    )
