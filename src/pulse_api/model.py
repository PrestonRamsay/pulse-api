"""Load models/latenet.pt once and score requests with Project 1's own encoding code."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pulse_api.calendar_features import add_calendar_features
from pulse_api.latenet_data import CATEGORICAL, encode, numeric_inputs
from pulse_api.latenet_model import load_latenet

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "latenet.pt"
LOCAL_TZ = "America/New_York"  # training timestamps are Boston wall-clock time, no offset


class SidecarMismatch(RuntimeError):
    """models/latenet.json does not describe the checkpoint next to it."""


def check_sidecar(meta: dict, saved: dict, file_md5: str) -> None:
    """Refuse to serve if the sidecar and the checkpoint disagree on anything the encoder uses."""
    problems = []
    if meta["model"]["md5"] != file_md5:
        problems.append(f"md5 {meta['model']['md5']} in sidecar, {file_md5} on disk")
    inputs = meta["inputs"]
    if inputs["categorical_order"] != CATEGORICAL:
        problems.append(f"categorical order {inputs['categorical_order']} != encoder {CATEGORICAL}")
    state = saved["state_dict"]
    for i, c in enumerate(inputs["categorical"]):
        rows = state[f"embeddings.{i}.weight"].shape[0]
        if c["vocab_size"] != len(saved["vocab"][c["name"]]) or c["embedding_rows"] != rows \
                or rows != c["vocab_size"] + 1:
            problems.append(f"{c['name']}: sidecar vocab {c['vocab_size']} / rows {c['embedding_rows']}, "
                            f"checkpoint vocab {len(saved['vocab'][c['name']])} / rows {rows}")
    history = [n for n in inputs["numeric_order"] if n.startswith("rate_")]
    if history != list(saved["scaling"]["history"]):
        problems.append("history rate order differs from the checkpoint's scaling order")
    if inputs["n_numeric"] != saved["n_numeric"] or len(inputs["numeric_order"]) != saved["n_numeric"]:
        problems.append(f"n_numeric {inputs['n_numeric']} in sidecar, {saved['n_numeric']} in checkpoint")
    if not 0.0 < meta["decision"]["threshold"] < 1.0:
        problems.append(f"threshold {meta['decision']['threshold']} is not between 0 and 1")
    if problems:
        raise SidecarMismatch("; ".join(problems))


class LateModel:
    """The trained network plus the vocabulary and scaling it was trained with.

    The decision threshold comes from the sidecar (models/latenet.json), which is checked
    against the checkpoint before anything is served."""

    def __init__(self, path=None):
        path = Path(path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
        self.model, self.saved = load_latenet(path)
        self.vocab = self.saved["vocab"]
        self.scaling = self.saved["scaling"]
        file_md5 = hashlib.md5(path.read_bytes()).hexdigest()
        self.metadata = json.loads(path.with_suffix(".json").read_text())
        check_sidecar(self.metadata, self.saved, file_md5)
        self.threshold = float(self.metadata["decision"]["threshold"])
        self.history_columns = list(self.scaling["history"])
        # Short content hash: names the exact file being served.
        self.version = "latenet-" + file_md5[:8]
        torch.set_num_threads(1)  # one small request at a time; extra threads only add overhead

    def frame(self, trip: dict) -> pd.DataFrame:
        """One request as the one-row DataFrame the Project 1 encoder expects.

        `scheduled` becomes a Boston wall-clock timestamp with no offset, the form training
        used, and Project 1's add_calendar_features derives hour and day_of_week from it."""
        scheduled = pd.Timestamp(trip["scheduled"])
        if scheduled.tzinfo is not None:
            scheduled = scheduled.tz_convert(LOCAL_TZ).tz_localize(None)
        df = pd.DataFrame([{**trip, "scheduled": scheduled}])
        df["scheduled"] = df["scheduled"].astype("datetime64[us]")
        return add_calendar_features(df)

    def unseen(self, df: pd.DataFrame) -> list[str]:
        """Categorical inputs not in the training vocabulary (they encode to index 0)."""
        return [c for c in CATEGORICAL if str(df[c].iloc[0]) not in self.vocab[c]]

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        idx = encode(df, self.vocab)
        cat = torch.from_numpy(np.column_stack([idx[c] for c in CATEGORICAL]))
        num = torch.from_numpy(numeric_inputs(df, self.scaling))
        return torch.sigmoid(self.model(cat, num)).numpy()

    def predict(self, trip: dict) -> dict:
        df = self.frame(trip)
        p = float(self.predict_proba(df)[0])
        return {
            "probability_late": p,
            "late": p >= self.threshold,
            "threshold": self.threshold,
            "unseen": self.unseen(df),
            "model_version": self.version,
        }
