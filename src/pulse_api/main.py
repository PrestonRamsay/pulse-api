"""The FastAPI app: GET /health (open), POST /predict (needs the API key).

    uvicorn pulse_api.main:app --app-dir src --port 8000
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request

from pulse_api.model import LateModel
from pulse_api.schemas import Health, Prediction, TripInput
from pulse_api.security import expected_key, require_key

log = logging.getLogger("pulse_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    expected_key()                     # fail at startup, not on the first request
    app.state.model = LateModel()      # loaded once, shared by every request
    log.info("model %s loaded", app.state.model.version)
    yield


app = FastAPI(
    title="pulse-api",
    description="Chance that an MBTA bus departure runs more than 3 minutes late.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    """Server-side time per request, returned in a header so clients can compare it with theirs."""
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
    return response


@app.get("/health", response_model=Health)
def health(request: Request):
    model = request.app.state.model
    return {"status": "ok", "model_loaded": model is not None, "model_version": model.version}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_key)])
def predict(trip: TripInput, request: Request):
    return request.app.state.model.predict(trip.model_dump())
