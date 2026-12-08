"""The model class and encoder are Project 1's code, not a rewrite."""

import inspect

from pulse_api import latenet_data, latenet_model


def test_encoder_is_project1_code():
    src = inspect.getsource(latenet_data.encode)
    assert '.astype(str).map(vocab[col]).fillna(0).astype("int64")' in src


def test_model_class_uses_copied_column_order():
    assert latenet_model.CATEGORICAL is latenet_data.CATEGORICAL
    assert latenet_data.CATEGORICAL == ["route_id", "stop_id", "hour", "day_of_week", "point_type"]
