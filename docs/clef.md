# Clef-2 decision API

`./splash serve-clef` serves Cloudflare's original Clef-2 text model with its
matching joint head. It is a decision-only `/v1/systemone` server, not a chat
or text-generation server. Use the original text checkpoint and matching head
from the same revision; do not use an adapter or a chat checkpoint.

## Prepare the environments and checkpoint

Create Splash's front environment and the separate Clef worker environment
with Python 3.12. Keep their dependencies separate:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r install/requirements.txt

python3.12 -m venv .venv-clef
.venv-clef/bin/python -m pip install -r runtime/clef/requirements.txt
```

Allow at least 107 GiB of free disk space for the checkpoint, then download
the exact revision:

```sh
.venv/bin/hf download Cloudflare/clef-2 \
  --revision 0fe0dd34811ce7402715d7f37ea48ae3147394df \
  --exclude '*.py' \
  --local-dir clef-2
```

## Start the server

```text
./splash serve-clef --checkpoint DIR --worker-python PATH [--port PORT] [--device cpu|mps] [--api-key KEY]
```

For example:

```sh
./splash serve-clef \
  --checkpoint "$PWD/clef-2" \
  --worker-python "$PWD/.venv-clef/bin/python"
```

The server binds to `127.0.0.1` only; there is no host override. `--api-key`
adds bearer-token or `x-api-key` authentication without changing that
loopback-only binding.

CPU is the default device. `--device mps` is experimental: it uses PyTorch
MPS rather than Splash's native Metal kernels. A full run on a 128 GiB
M5 Max was stopped due to memory pressure before the first answer. Use CPU
for a resident service. A System One record accepts at most 16,384 input tokens.

## Health

After the server starts, its health endpoint returns:

```sh
curl http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

Replace `8000` with the value passed to `--port`.

## Submit a System One decision

Send decisions to `POST /v1/systemone`. This Paris request uses the `noul` and
`choice` forms:

```sh
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": "Paris is in France.",
    "questions": {
      "fact": {
        "type": "noul",
        "instructions": "Is Paris in France?"
      },
      "country": {
        "type": "choice",
        "instructions": "Which country contains Paris?",
        "criteria": {
          "fr": "France",
          "de": "Germany"
        }
      }
    }
  }'
```

When the server uses `--api-key KEY`, add
`-H 'Authorization: Bearer KEY'` to that request. Example response (rounded):

```json
{
  "model": "Cloudflare/clef-2",
  "answers": {
    "fact": {
      "type": "noul",
      "noul": 0.99688
    },
    "country": {
      "type": "choice",
      "choice": "fr",
      "probabilities": {
        "fr": 0.999,
        "de": 0.001
      },
      "confidence": 0.98855
    }
  },
  "usage": {
    "input_tokens": 209,
    "output_tokens": 0
  }
}
```

`confidence` describes the concentration of the option distribution. Use
`probabilities` for the model's estimate for each label. All questions
share one forward pass. If the worker is busy, another decision request
receives HTTP 529. Chat and generation routes are unavailable in this mode.
