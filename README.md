# pulse-api

Serving the pulse MBTA bus-delay model (TripleTen Project 1) as a production-style service.
Given one scheduled departure at a timepoint, it returns the chance that the bus runs **more than
3 minutes late**.

## Layout

```
src/pulse_api/
  latenet_model.py   the model class, copied verbatim from Project 1 (only the import line changed)
  latenet_data.py    the encoder (encode, logit, numeric_inputs), copied verbatim from Project 1
  model.py           loads models/latenet.pt once and scores with the two files above
  schemas.py         request and response bodies (pydantic)
  security.py        the API key (X-API-Key header, value from the API_KEY env variable)
  main.py            the FastAPI app and routes
models/latenet.pt    the trained network from Project 1 (DVC md5 fcde3796...)
tests/               requests to the real model, no mocks
scripts/latency.py   times real requests against a running service
Dockerfile
requirements.txt     every version pinned; torch is installed separately
```

The model class and encoder are not rewritten: if a service prediction ever disagrees with a
notebook, both sides ran the same encoding code. `tests/test_api.py` checks five real
validation rows against the probabilities Project 1's own code gave for them
(`tests/data/project1_examples.json`, made by `tests/data/make_project1_examples.py` in the
Project 1 repo).

## API

| Method | Path | Key | What it does |
|---|---|---|---|
| GET | `/health` | no | `{"status": "ok", "model_loaded": true, "model_version": "latenet-fcde3796"}` |
| POST | `/predict` | `X-API-Key` | one departure in, `probability_late` and `late` out |
| GET | `/docs` | no | interactive OpenAPI docs |

Request body (`scripts/example_request.json` is a full one): `route_id`, `stop_id`, `hour` (0-23),
`day_of_week` (0 = Monday), `point_type` (Startpoint/Midpoint/Endpoint), `direction_id`
(Inbound/Outbound), `standard_type` (Headway/Schedule), `time_point_order` (optional), and the 16
recent late rates `rate_{network,route,stop,slot}_{7,14,28,56}d`, each 0-1. Every input is known
before the trip runs; unknown fields (such as `delay_min`) are rejected with 422.

Response: `probability_late`, `late` (probability at or above `threshold`, 0.5 as trained),
`unseen` (route, stop etc. the model never saw in training; they are scored as "unknown"), and
`model_version` (first 8 characters of the model file's md5).

**Limit for now:** the caller sends the 16 late rates. In Project 1 they are computed each
morning from earlier days of LAMP data; a lookup that fills them in server-side from
route/stop/hour is a later step, not part of Task 1.

## Run it

Locally (Python 3.12):

```powershell
py -3.12 -m venv venv
venv\Scripts\pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\pip install -r requirements-dev.txt
venv\Scripts\python -m pytest
```

In Docker:

```powershell
docker build -t pulse-api:0.1.0 .
$env:API_KEY = & venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe(24))"
docker run -d --name pulse-api -p 8000:8000 -e API_KEY=$env:API_KEY pulse-api:0.1.0
curl.exe -s http://localhost:8000/health
curl.exe -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -H "X-API-Key: $env:API_KEY" --data "@scripts/example_request.json"
venv\Scripts\python scripts\latency.py --repeats 500
```

The key is never in the code or the image: the container refuses to start without `API_KEY`.

## Evidence

Recorded 2026-12-08 on a Windows 11 laptop (Intel CPU, no GPU), Docker 29.8.1,
image `pulse-api:0.1.0` (1.65 GB, about 195 MiB RAM in use while serving).

**Tests: 23 passed** (`venv\Scripts\python -m pytest`), all against the real `latenet.pt`:
Project 1 parity on 5 validation rows (within 1e-5), response shape and threshold, repeat calls
identical, late rates move the prediction, unseen route still scored, health without a key,
401 for a missing or wrong key, 422 for bad hours, days, rates, categories, a missing rate, or
a post-trip field.

**The container answers** (`docker run`, then a real request; container health check: `healthy`):

```
GET /health                     -> {"status":"ok","model_loaded":true,"model_version":"latenet-fcde3796"}
POST /predict (no key)          -> 401
POST /predict (example request) -> HTTP/1.1 200 OK
                                   x-process-time-ms: 7.76
                                   {"probability_late":0.9617824554443359,"late":true,"threshold":0.5,
                                    "unseen":[],"model_version":"latenet-fcde3796"}
```

The example is route 238, stop 41031, Midpoint, 19:00 on Tuesday 15 Sep 2026 (validation). It
really was late. Project 1's own code gives 0.9617823 for the same row, so the container agrees
to 7 decimal places.

**Latency** (`scripts/latency.py --repeats 500`, one request at a time after 10 warm-up calls):

```
round trip (client)  n=500  median   6.64 ms  p95   7.70 ms  max  15.78 ms
server time          n=500  median   4.21 ms  p95   4.78 ms  max   6.38 ms
PASS: round-trip p95 7.70 ms against the 200 ms bar
```

"Round trip" is what a client on the same machine sees (HTTP, JSON, Docker's port forwarding);
"server time" is measured inside the app from request in to response out (`X-Process-Time-Ms`).
Model loading happens once at startup and is not in these numbers.
