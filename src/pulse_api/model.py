"""Load models/latenet.pt once and score requests with Project 1's own encoding code."""

import hashlib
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


class LateModel:
    """The trained network plus the vocabulary and scaling it was trained with."""

    def __init__(self, path=None):
        path = Path(path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
        self.model, self.saved = load_latenet(path)
        self.vocab = self.saved["vocab"]
        self.scaling = self.saved["scaling"]
        self.threshold = float(self.saved["config"]["train"]["threshold"])
        self.history_columns = list(self.scaling["history"])
        # Short content hash: names the exact file being served.
        self.version = "latenet-" + hashlib.md5(path.read_bytes()).hexdigest()[:8]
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
