# Run from the Project 1 repo root with its venv (needs its data splits):
#   venv\Scripts\python <this file> <out.json>
# Builds real validation rows exactly as Project 1's load_eval_split does (history from earlier
# service days only), keeps their scheduled timestamp, and scores them with Project 1's own
# model and encoding code. The service must give the same probabilities.
import json
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from src.features import add_day_type, add_history_features, history_feature_names
from src.latenet_data import CATEGORICAL, SPLIT_DIR, encode, numeric_inputs
from src.latenet_model import load_latenet

model, saved = load_latenet("models/latenet.pt")
h = saved["config"]["history"]
frames = [pd.read_parquet(SPLIT_DIR / f"{n}.parquet") for n in ("train", "val")]
both = add_day_type(pd.concat(frames, ignore_index=True))
both = add_history_features(both, both, windows=tuple(h["windows"]), smoothing=h["smoothing"])
hist = history_feature_names(tuple(h["windows"]), counts=False)
val = both[both["service_date"] >= frames[-1]["service_date"].min()]
last = val[val["service_date"] == val["service_date"].max()]
# Four random departures plus one after midnight (service date and clock date differ).
rows = pd.concat([last.sample(4, random_state=0),
                  last[last["scheduled"].dt.normalize() > last["service_date"]].sample(1, random_state=0)])

idx = encode(rows, saved["vocab"])
cat = torch.from_numpy(np.column_stack([idx[c] for c in CATEGORICAL]))
num = torch.from_numpy(numeric_inputs(rows, saved["scaling"]))
with torch.no_grad():
    probs = torch.sigmoid(model(cat, num)).numpy()

out = []
for (_, r), p in zip(rows.iterrows(), probs):
    req = {c: str(r[c]) for c in ["route_id", "stop_id", "point_type", "direction_id", "standard_type"]}
    req["scheduled"] = r["scheduled"].isoformat()
    req["time_point_order"] = None if pd.isna(r["time_point_order"]) else float(r["time_point_order"])
    req.update({c: float(r[c]) for c in hist})
    out.append({"request": req, "service_date": str(r["service_date"].date()),
                "training_hour": int(r["hour"]), "training_day_of_week": int(r["day_of_week"]),
                "late": int(r["late"]), "project1_probability": float(p)})
with open(sys.argv[1], "w") as f:
    json.dump(out, f, indent=1)
for o in out:
    print(o["request"]["route_id"], o["request"]["scheduled"], o["service_date"],
          o["training_hour"], o["training_day_of_week"], round(o["project1_probability"], 6))
