"""The model class and encoder are Project 1's code, not a rewrite."""

import inspect

from pulse_api import calendar_features, latenet_data, latenet_model


def test_encoder_is_project1_code():
    src = inspect.getsource(latenet_data.encode)
    assert '.astype(str).map(vocab[col]).fillna(0).astype("int64")' in src


def test_model_class_uses_copied_column_order():
    assert latenet_model.CATEGORICAL is latenet_data.CATEGORICAL
    assert latenet_data.CATEGORICAL == ["route_id", "stop_id", "hour", "day_of_week", "point_type"]


def test_calendar_is_project1_code():
    src = inspect.getsource(calendar_features.add_calendar_features)
    assert 'df["day_of_week"] = df["scheduled"].dt.day_of_week.astype("int8")  # Monday = 0' in src
    assert 'df["hour"] = df["scheduled"].dt.hour.astype("int8")' in src
