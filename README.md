# pulse-api

Serving the pulse MBTA bus-delay model (TripleTen Project 1) as a production-style service.
Given one scheduled departure at a timepoint, it returns the chance that the bus runs **more than
3 minutes late**.

## Layout

```
src/pulse_api/
  latenet_model.py   the model class, copied verbatim from Project 1 (only the import line changed)
  latenet_data.py    the encoder (encode, logit, numeric_inputs), copied verbatim from Project 1
  calendar_features.py  hour and day_of_week from the scheduled time, copied verbatim from Project 1
  model.py           loads models/latenet.pt once at startup, checks it against the sidecar,
                     and scores with the files above
  schemas.py         request and response bodies (pydantic)
  security.py        the API key (X-API-Key header, value from the API_KEY env variable)
  main.py            the FastAPI app and routes
models/latenet.pt    the trained network from Project 1 (DVC md5 fcde3796...)
models/latenet.json  its metadata sidecar (see below)
tests/               requests to the real model, no mocks
scripts/latency.py   times real requests against a running service
scripts/make_metadata.py  writes models/latenet.json from the checkpoint
Dockerfile
requirements.txt     every version pinned; torch is installed separately
```

The model class, encoder and calendar features are not rewritten: if a service prediction ever
disagrees with a notebook, both sides ran the same encoding code. `tests/test_api.py` checks five
real validation rows (one of them after midnight) against the probabilities Project 1's own code
gave for them (`tests/data/project1_examples.json`, made by `tests/data/make_project1_examples.py`
in the Project 1 repo).

### Metadata sidecar: `models/latenet.json`

Written by `scripts/make_metadata.py`. Every number the checkpoint holds (vocab sizes, embedding
shapes, scaling, md5) is read from the checkpoint, not typed. Provenance and scores are copied from
Project 1's MLflow run `latenet_final` (`1ac5d213...`, commit `fae87ae`) and REPORT.md. It records:

- **Vocab sizes and the unknown slot:** route 151, stop 1146, hour 24, day of week 7, point type 3
  training values. Each embedding table has one more row (152, 1147, 25, 8, 4), because index 0 is
  "never seen in training". (The comment in Project 1's `configs/latenet_final.yaml` says
  155 / 1163, which is stale; the checkpoint is the source.)
- **Feature order, in the encoder's order.** Categorical: `route_id, stop_id, hour, day_of_week,
  point_type`. Numeric (20): `direction_inbound, weekend, standard_headway,
  time_point_order_scaled`, then the 16 rates network/route/stop/slot x 7/14/28/56 days, each with
  the mean and std used to standardize its logit. 62 embedding dims + 20 = 82, the first layer's
  width.
- **The decision threshold: 0.35**, fixed on validation before the single test run. The
  checkpoint's own config says 0.5, but that value only set the validation accuracy logged during
  training. The service takes its threshold from the sidecar.
- Training windows and rows, data versions (DVC md5s), and validation and test scores, including
  the known issue: on later data the ranking holds but the probability level drops.

At startup the service refuses to run if the sidecar and checkpoint disagree on the md5, a vocab
size, the unknown slot, the categorical or numeric order, the number of numeric inputs, or a
threshold outside 0-1. `tests/test_metadata.py` checks each of those, and checks the numeric
order by sending one row through the copied `numeric_inputs` and comparing each column with its
name.

### Four things checked by hand

- **The model loads once, at startup** (`lifespan` in `main.py`), never in a request handler.
  `/predict` gets the already-loaded model through a dependency.
- **Every feature is computed the way training computed it.** The request carries the
  `scheduled` time, and Project 1's own `add_calendar_features` derives `hour` and
  `day_of_week` from it. That matters after midnight: training used the clock date, so a 00:24
  trip on Tuesday's service counts as Wednesday, hour 0 (tested). Unseen categories go to index 0,
  a blank `time_point_order` takes the training median, and the rates are logit-standardized with
  the training means, all inside the copied `encode` and `numeric_inputs`.
- **`/health` tells the truth:** 200 with `model_loaded: true` only when the model is in memory,
  otherwise 503 with `model_loaded: false`, and `/predict` refuses with 503 too (tested by
  removing the model from a running app).
- **It listens on every interface inside the container** (`--host 0.0.0.0` in the Dockerfile
  `CMD`; the container log says `Uvicorn running on http://0.0.0.0:8000`), which is why the
  requests below reach it from the host.

## API

| Method | Path | Key | What it does |
|---|---|---|---|
| GET | `/health` | no | `{"status": "ok", "model_loaded": true, "model_version": "latenet-fcde3796"}` |
| POST | `/predict` | `X-API-Key` | one departure in, `probability_late` and `late` out |
| GET | `/docs` | no | interactive OpenAPI docs |

Only `/predict` needs the key: `/health` stays open so Docker (and later nginx) can check the
container without a secret, and `/docs` shows only the schema.

Request body (`scripts/example_request.json` is a full one). The fields are the model's inputs
from the ML spec (section 3), under the spec's own names:

| Field | Type | Notes |
|---|---|---|
| `route_id`, `stop_id` | text | MBTA ids, e.g. `"238"`, `"41031"`; unseen ones are allowed and listed in `unseen` |
| `scheduled` | date-time | scheduled departure; no offset = Boston local time, with an offset it is converted |
| `point_type` | `Startpoint` / `Midpoint` / `Endpoint` | timepoint position |
| `direction_id` | `Inbound` / `Outbound` | |
| `standard_type` | `Headway` / `Schedule` | |
| `time_point_order` | number, 1 or more, optional | blank uses the training median (4) |
| `rate_{network,route,stop,slot}_{7,14,28,56}d` | 16 numbers, 0-1 | recent late rates from earlier service days |

Every input is known before the trip runs. Anything else, such as `delay_min`, is rejected.
A bad request gets a 422 that lists each problem as `{"field": ..., "problem": ...}`.

Response: `probability_late`, `late` (probability at or above `threshold`, 0.35 from the sidecar),
`unseen` (route, stop etc. the model never saw in training; they are scored as "unknown"), and
`model_version` (first 8 characters of the model file's md5).

**Limit for now:** the caller sends the 16 late rates. In Project 1 they are computed each
morning from earlier days of LAMP data; a lookup that fills them in server-side from
route, stop and scheduled time is a later step, not part of Task 1.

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

Recorded 2026-12-08 on a Windows 11 laptop (Intel CPU, no GPU), Docker 29.8.1, image
`pulse-api:0.1.0` (1.65 GB; about 210 MiB of memory in use while serving; container health check
`healthy`; log line `Uvicorn running on http://0.0.0.0:8000`). Every response below came from the
running container, called from the host with `curl` (date and server headers trimmed).

**Tests: 45 passed** (`venv\Scripts\python -m pytest`), all against the real `latenet.pt`,
nothing mocked: Project 1 parity on 5 validation rows (within 1e-5), after-midnight calendar
features, UTC offset handling, response shape and threshold, repeat calls identical, late rates
move the prediction, unseen route still scored, `/health` truthful with and without the model,
401 for a missing or wrong key, 422 for bad times, categories, rates, a missing rate or a
post-trip field, that the copied code is Project 1's, and that the sidecar matches the
checkpoint (vocab sizes, unknown slot, feature order, threshold; seven broken sidecars refused).

### One real prediction

`scripts/example_request.json`: route 238, stop 41031, Outbound, Midpoint, scheduled
2026-09-15 19:35 (a validation day; the bus really was late).

```
POST /predict   X-API-Key: <key>

HTTP/1.1 200 OK
content-type: application/json
x-process-time-ms: 36.11

{"probability_late":0.9617824554443359,"late":true,"threshold":0.35,"unseen":[],"model_version":"latenet-fcde3796"}
```

Project 1's own code gives 0.9617823 for the same row, so the container agrees to 7 decimal
places. (36.1 ms was this first, cold call; warm calls are below.)

```
GET /health

HTTP/1.1 200 OK
{"status":"ok","model_loaded":true,"model_version":"latenet-fcde3796"}
```

### 401: no key, wrong key

```
POST /predict   (no X-API-Key header)

HTTP/1.1 401 Unauthorized
www-authenticate: APIKey
{"detail":"missing or wrong API key"}

POST /predict   X-API-Key: wrong-key

HTTP/1.1 401 Unauthorized
www-authenticate: APIKey
{"detail":"missing or wrong API key"}
```

### 422: bad input

The example request with five things broken at once: `scheduled` is `"not a time"`,
`point_type` is `"Somewhere"`, `rate_route_28d` is missing, `rate_slot_7d` is 1.5, and a
post-trip field `delay_min` was added.

```
HTTP/1.1 422 Unprocessable Entity
{"detail":"invalid input","errors":[
  {"field":"scheduled","problem":"Input should be a valid datetime or date, invalid character in year"},
  {"field":"point_type","problem":"Input should be 'Startpoint', 'Midpoint' or 'Endpoint'"},
  {"field":"rate_route_28d","problem":"Field required"},
  {"field":"rate_slot_7d","problem":"Input should be less than or equal to 1"},
  {"field":"delay_min","problem":"Extra inputs are not permitted"}]}
```

### Latency of a single prediction, through the container

`scripts/latency.py --repeats 500`: one request at a time from the host to the container, after
10 warm-up calls.

```
round trip (client)  n=500  median   8.13 ms  p95   9.11 ms  max  15.80 ms
server time          n=500  median   5.62 ms  p95   6.31 ms  max  13.07 ms
PASS: round-trip p95 9.11 ms against the 200 ms bar
```

"Round trip" is what a client on the same machine sees (HTTP, JSON and Docker's port forwarding
included); "server time" is measured inside the app from request in to response out
(`X-Process-Time-Ms`). Loading the model happens once at startup and is not in these numbers.
