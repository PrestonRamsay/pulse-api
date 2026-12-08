"""The FastAPI app: GET /health (open), POST /predict (needs the API key).

    uvicorn pulse_api.main:app --app-dir src --port 8000
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pulse_api.model import LateModel
from pulse_api.schemas import Health, Prediction, TripInput
from pulse_api.security import expected_key, require_key

log = logging.getLogger("pulse_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    expected_key()                     # fail at startup, not on the first request
    app.state.model = LateModel()      # loaded once here, never inside a request handler
    log.info("model %s loaded", app.state.model.version)
    yield
    app.state.model = None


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


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    """422 with one plain line per problem: which field, and what is wrong with it."""
    problems = []
    for err in exc.errors():
        loc = [str(p) for p in err["loc"] if p != "body"]
        problems.append({"field": ".".join(loc) or "body", "problem": err["msg"]})
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        content={"detail": "invalid input", "errors": problems})


def loaded_model(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "model not loaded")
    return model


@app.get("/health", response_model=Health, responses={503: {"model": Health}})
def health(request: Request):
    """Open (no key). 200 only when the model is actually in memory; otherwise 503."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            content={"status": "unavailable", "model_loaded": False, "model_version": None})
    return {"status": "ok", "model_loaded": True, "model_version": model.version}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_key)])
def predict(trip: TripInput, model: LateModel = Depends(loaded_model)):
    return model.predict(trip.model_dump())
