"""The sidecar (models/latenet.json) must describe the checkpoint it sits next to."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pulse_api.latenet_data import CATEGORICAL, numeric_inputs
from pulse_api.model import DEFAULT_MODEL_PATH, SidecarMismatch, check_sidecar

META = json.loads(DEFAULT_MODEL_PATH.with_suffix(".json").read_text())
SAVED = torch.load(DEFAULT_MODEL_PATH)
MD5 = hashlib.md5(Path(DEFAULT_MODEL_PATH).read_bytes()).hexdigest()


def test_sidecar_matches_checkpoint():
    check_sidecar(META, SAVED, MD5)


@pytest.mark.parametrize("i,col", list(enumerate(CATEGORICAL)))
def test_vocab_sizes_and_unknown_slot(i, col):
    """Each embedding table has one row per training value plus row 0 for 'unknown'."""
    entry = META["inputs"]["categorical"][i]
    rows = SAVED["state_dict"][f"embeddings.{i}.weight"].shape[0]
    assert entry["name"] == col
    assert entry["vocab_size"] == len(SAVED["vocab"][col])
    assert entry["embedding_rows"] == rows == entry["vocab_size"] + 1
    assert entry["unknown_index"] == 0 and 0 not in SAVED["vocab"][col].values()


def test_input_width_adds_up():
    dims = sum(c["embedding_dim"] for c in META["inputs"]["categorical"])
    assert dims + META["inputs"]["n_numeric"] == META["model"]["architecture"]["mlp_input_width"]


def test_numeric_order_is_the_encoders_order():
    """Feed one row through the copied numeric_inputs and check each column against its name."""
    rates = {c: 0.1 + 0.05 * j for j, c in enumerate(SAVED["scaling"]["history"])}
    row = pd.DataFrame([{"direction_id": "Inbound", "day_of_week": 5, "standard_type": "Headway",
                         "time_point_order": 7.0, **rates}])
    x = numeric_inputs(row, SAVED["scaling"])[0]
    by_name = dict(zip(META["inputs"]["numeric_order"], x))
    assert len(by_name) == len(x) == META["inputs"]["n_numeric"]
    assert by_name["direction_inbound"] == 1.0
    assert by_name["weekend"] == 1.0
    assert by_name["standard_headway"] == 1.0
    assert by_name["time_point_order_scaled"] == pytest.approx(7.0 / 14.0)
    for entry in META["inputs"]["numeric"][4:]:
        p = rates[entry["name"]]
        expected = (np.log(p / (1 - p)) - entry["mean"]) / entry["std"]
        assert by_name[entry["name"]] == pytest.approx(expected, rel=1e-5)


def test_threshold_is_recorded_and_used(client):
    """0.35 was fixed on validation; the checkpoint's 0.5 only scored training-time accuracy."""
    assert META["decision"]["threshold"] == 0.35
    assert SAVED["config"]["train"]["threshold"] == 0.5
    assert client.app.state.model.threshold == 0.35


def broken(change):
    meta = copy.deepcopy(META)
    change(meta)
    return meta


@pytest.mark.parametrize("change", [
    lambda m: m["inputs"]["categorical"][0].update(vocab_size=152),          # off by one: counted the unknown slot
    lambda m: m["inputs"]["categorical"][1].update(embedding_rows=1146),
    lambda m: m["inputs"]["categorical_order"].reverse(),
    lambda m: m["inputs"]["numeric_order"].reverse(),
    lambda m: m["inputs"].update(n_numeric=19),
    lambda m: m["decision"].update(threshold=35),
    lambda m: m["model"].update(md5="0" * 32),
], ids=["vocab_off_by_one", "rows", "cat_order", "num_order", "n_numeric", "threshold", "md5"])
def test_mismatch_refuses_to_serve(change):
    with pytest.raises(SidecarMismatch):
        check_sidecar(broken(change), SAVED, MD5)
