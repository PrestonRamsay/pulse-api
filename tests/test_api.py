"""Requests to the real model through the HTTP layer. Nothing is mocked."""

import pytest

from conftest import EXAMPLES


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: f"{e['request']['route_id']}-{e['request']['stop_id']}")
def test_matches_project1_prediction(client, auth, example):
    """Same row, same model file, same encoding code: the service must give Project 1's number."""
    r = client.post("/predict", json=example["request"], headers=auth)
    assert r.status_code == 200
    assert r.json()["probability_late"] == pytest.approx(example["project1_probability"], abs=1e-5)


def test_prediction_shape(client, auth, trip):
    body = client.post("/predict", json=trip, headers=auth).json()
    assert 0.0 <= body["probability_late"] <= 1.0
    assert body["late"] == (body["probability_late"] >= body["threshold"])
    assert body["threshold"] == 0.35  # from models/latenet.json, fixed on validation
    assert body["unseen"] == []
    assert body["model_version"].startswith("latenet-")


def test_same_input_same_answer(client, auth, trip):
    """Dropout is off at serving time, so repeated calls agree exactly."""
    a = client.post("/predict", json=trip, headers=auth).json()["probability_late"]
    b = client.post("/predict", json=trip, headers=auth).json()["probability_late"]
    assert a == b


def test_rates_move_the_prediction(client, auth, trip):
    """A stop that is almost never late should score lower than one that is almost always late."""
    low = {**trip, **{k: 0.02 for k in trip if k.startswith("rate_")}}
    high = {**trip, **{k: 0.98 for k in trip if k.startswith("rate_")}}
    p_low = client.post("/predict", json=low, headers=auth).json()["probability_late"]
    p_high = client.post("/predict", json=high, headers=auth).json()["probability_late"]
    assert p_low < p_high


def test_unseen_route_still_scored(client, auth, trip):
    body = client.post("/predict", json={**trip, "route_id": "NOT-A-ROUTE"}, headers=auth).json()
    assert body["unseen"] == ["route_id"]
    assert 0.0 <= body["probability_late"] <= 1.0


def test_blank_time_point_order(client, auth, trip):
    r = client.post("/predict", json={**trip, "time_point_order": None}, headers=auth)
    assert r.status_code == 200


def test_health_needs_no_key(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_timing_header(client, auth, trip):
    r = client.post("/predict", json=trip, headers=auth)
    assert float(r.headers["X-Process-Time-Ms"]) >= 0


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}], ids=["missing", "wrong"])
def test_key_required(client, trip, headers):
    r = client.post("/predict", json=trip, headers=headers)
    assert r.status_code == 401


@pytest.mark.parametrize("change", [
    {"scheduled": "not a time"},
    {"scheduled": "2026-09-15T25:00:00"},
    {"hour": 19},                # hour and day_of_week are derived from scheduled, not sent
    {"rate_slot_7d": 1.5},
    {"point_type": "Somewhere"},
    {"direction_id": "Up"},
    {"delay_min": 4},            # post-trip data is not accepted, ever
], ids=lambda c: next(iter(c)))
def test_bad_input_rejected(client, auth, trip, change):
    r = client.post("/predict", json={**trip, **change}, headers=auth)
    assert r.status_code == 422


def test_missing_rate_rejected(client, auth, trip):
    del trip["rate_route_28d"]
    assert client.post("/predict", json=trip, headers=auth).status_code == 422


def test_422_names_the_field(client, auth, trip):
    body = client.post("/predict", json={**trip, "rate_slot_7d": 1.5}, headers=auth).json()
    assert body["detail"] == "invalid input"
    assert body["errors"] == [{"field": "rate_slot_7d", "problem": "Input should be less than or equal to 1"}]


def test_after_midnight_uses_clock_date(client, trip):
    """Training took hour and day_of_week from the scheduled clock time (Project 1
    make_splits.add_calendar_features): 00:24 on Wednesday's date is Wednesday, hour 0,
    even though the trip belongs to Tuesday's service."""
    late_night = next(e for e in EXAMPLES if e["training_hour"] == 0)
    model = client.app.state.model
    df = model.frame(late_night["request"])
    assert int(df["hour"].iloc[0]) == late_night["training_hour"] == 0
    assert int(df["day_of_week"].iloc[0]) == late_night["training_day_of_week"] == 2


def test_utc_offset_is_converted_to_boston(client, auth, trip):
    """19:35 in Boston on 15 Sep (EDT, UTC-4) is 23:35 UTC: same departure, same answer."""
    local = {**trip, "scheduled": "2026-09-15T19:35:00"}
    utc = {**trip, "scheduled": "2026-09-15T23:35:00Z"}
    a = client.post("/predict", json=local, headers=auth).json()["probability_late"]
    b = client.post("/predict", json=utc, headers=auth).json()["probability_late"]
    assert a == b


def test_health_tells_the_truth_without_model(client, auth, trip):
    """If the model is not in memory, /health says so (503) and /predict refuses."""
    saved, client.app.state.model = client.app.state.model, None
    try:
        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["model_loaded"] is False
        assert client.post("/predict", json=trip, headers=auth).status_code == 503
    finally:
        client.app.state.model = saved
