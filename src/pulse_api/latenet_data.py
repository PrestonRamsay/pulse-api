"""Inputs for the latenet neural network: the serving half of Project 1's src/latenet_data.py.

Copied verbatim from Project 1 (the pulse repo) at commit 89c2c06, src/latenet_data.py:
the column lists (lines 14-17) and encode, logit and numeric_inputs (lines 79-89 and 103-114).
Only the training-side loaders (splits, history building, DataLoader) are left out, because
they need Project 1's database and data files. Do not edit these functions here: any change
belongs in Project 1 first, then copy it again, so the service and the notebooks encode alike.
"""

import numpy as np
import pandas as pd

CATEGORICAL = ["route_id", "stop_id", "hour", "day_of_week", "point_type"]
FLAGS = ["direction_id", "standard_type"]
NUMERIC = ["time_point_order"]
LABEL = "late"


def encode(df, vocab):
    """Replace each categorical value with its index; unseen values become 0."""
    out = {}
    for col in CATEGORICAL:
        out[col] = df[col].astype(str).map(vocab[col]).fillna(0).astype("int64").to_numpy()
    return out

def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def numeric_inputs(df, scaling):
    """Flags, scaled timepoint order, and (if trained with history) standardized late rates."""
    order = df["time_point_order"].astype("float64").fillna(scaling["time_point_order_fill"])
    columns = [
        df["direction_id"].astype(str) == "Inbound",
        df["day_of_week"].isin([5, 6]),
        df["standard_type"].astype(str) == "Headway",
        order / scaling["time_point_order_max"],
    ]
    for col, (mean, std) in scaling.get("history", {}).items():
        columns.append((logit(df[col].to_numpy(dtype="float64")) - mean) / std)
    return np.column_stack(columns).astype("float32")
