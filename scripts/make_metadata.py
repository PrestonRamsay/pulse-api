"""Write models/latenet.json, the metadata sidecar for models/latenet.pt.

    venv\\Scripts\\python scripts\\make_metadata.py

Everything that can be read from the checkpoint is read from it (vocab sizes, embedding shapes,
numeric inputs and their scaling, file hash), so the sidecar cannot drift from the weights.
Provenance, the decision threshold and the scores are copied from Project 1's MLflow run
latenet_final (1ac5d213...) and REPORT.md, and are written out below by hand.
"""

import hashlib
import json
from pathlib import Path

import torch

from pulse_api.latenet_data import CATEGORICAL

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "latenet.pt"
SIDECAR = ROOT / "models" / "latenet.json"

# The four fixed numeric inputs, in the order numeric_inputs() stacks them.
BASE_NUMERIC = [
    {"name": "direction_inbound", "from": "direction_id", "transform": "1.0 if direction_id == 'Inbound' else 0.0"},
    {"name": "weekend", "from": "day_of_week", "transform": "1.0 if day_of_week in (5, 6) else 0.0"},
    {"name": "standard_headway", "from": "standard_type", "transform": "1.0 if standard_type == 'Headway' else 0.0"},
    {"name": "time_point_order_scaled", "from": "time_point_order",
     "transform": "time_point_order (blank -> fill) / max"},
]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def build():
    saved = torch.load(CHECKPOINT)
    cfg, vocab, scaling, state = saved["config"], saved["vocab"], saved["scaling"], saved["state_dict"]

    categorical = []
    for i, col in enumerate(CATEGORICAL):
        rows, dim = state[f"embeddings.{i}.weight"].shape
        categorical.append({
            "index": i, "name": col, "vocab_size": len(vocab[col]),
            "embedding_rows": int(rows), "embedding_dim": int(dim),
            "unknown_index": 0, "known_indexes": f"1..{len(vocab[col])}",
        })

    numeric = [dict(BASE_NUMERIC[0], index=0), dict(BASE_NUMERIC[1], index=1), dict(BASE_NUMERIC[2], index=2),
               dict(BASE_NUMERIC[3], index=3, fill=scaling["time_point_order_fill"],
                    max=scaling["time_point_order_max"])]
    for j, (col, (mean, std)) in enumerate(scaling["history"].items(), start=len(BASE_NUMERIC)):
        numeric.append({"index": j, "name": col, "from": col,
                        "transform": "(logit(clip(p, 0.001, 0.999)) - mean) / std",
                        "mean": mean, "std": std})

    return {
        "sidecar_version": 1,
        "model": {
            "name": "latenet",
            "file": CHECKPOINT.name,
            "md5": md5(CHECKPOINT),
            "size_bytes": CHECKPOINT.stat().st_size,
            "framework": "pytorch",
            "class": "LateNet (src/pulse_api/latenet_model.py, copied from Project 1)",
            "architecture": {"hidden": cfg["model"]["hidden"], "dropout": cfg["model"]["dropout"],
                             "mlp_input_width": int(state["mlp.0.weight"].shape[1])},
            "n_parameters": sum(v.numel() for v in state.values()),
            "output": "one logit; sigmoid(logit) = probability the departure is late",
        },
        "label": {
            "name": "late",
            "definition": "actual departure strictly more than 3 minutes after the scheduled time",
            "positive": 1,
        },
        "decision": {
            "threshold": 0.35,
            "rule": "late = probability_late >= threshold",
            "chosen_on": "validation (1-15 Sep 2026), before the single test run (Project 1 REPORT.md section 4)",
            "not_the_checkpoint_value": "the checkpoint's config.train.threshold (0.5) only set the "
                                        "validation accuracy logged during training",
        },
        "inputs": {
            "encoder": "src/pulse_api/latenet_data.py (encode, numeric_inputs), copied from Project 1",
            "categorical_order": CATEGORICAL,
            "categorical": categorical,
            "numeric_order": [n["name"] for n in numeric],
            "n_numeric": saved["n_numeric"],
            "numeric": numeric,
            "derived_at_serving": {
                "hour": "scheduled.hour (Boston wall clock)",
                "day_of_week": "scheduled.day_of_week, Monday = 0 (clock date, not service date)",
                "code": "src/pulse_api/calendar_features.py, copied from Project 1 make_splits.py",
            },
            "history": {"windows_days": cfg["history"]["windows"], "smoothing": cfg["history"]["smoothing"],
                        "rule": "late rates from service days strictly before the trip's own"},
        },
        "training": {
            "project1_commit": "fae87aed056af2436a31232f23925b4107a4881b",
            "mlflow_run": {"name": "latenet_final", "id": "1ac5d21372764130872211dab3d2fb77",
                           "experiment": cfg["experiment"]},
            "config": "configs/latenet_final.yaml (saved in the checkpoint with run_name 'final')",
            "trained": "2026-11-23",
            "seed": cfg["seed"],
            "train_window": "2026-07-15 to 2026-08-31 (July 1-14 used only as history burn-in)",
            "validation_window": "2026-09-01 to 2026-09-15",
            "test_window": "2026-09-16 to 2026-09-30",
            "rows": {"train": 3717368, "validation": 1155247},
            "data_dvc_md5": {"train": "9c76528a5a338970f93ee5e6e3928ce2",
                             "val": "e381cfc557b368f1f9360888e12f3d02",
                             "test": "b58c1d86758c22e0863529294b79a3cc"},
            "best_epoch": saved["best_epoch"],
        },
        "scores": {
            "validation": {"auc_roc": round(saved["best_val_auc_roc"], 4), "pr_auc": 0.696,
                           "accuracy_at_threshold": 0.656, "recall_at_threshold": 0.684,
                           "share_flagged_at_threshold": 0.523},
            "test": {"auc_roc": 0.7419, "pr_auc": 0.7152, "accuracy_at_threshold": 0.6707,
                     "recall_at_threshold": 0.5487, "precision_at_threshold": 0.7042,
                     "share_flagged_at_threshold": 0.376},
            "known_issue": "ranking holds on later data but the probability level drops (test mean "
                           "prediction 0.311 against 0.483 actual); no recalibration is applied",
        },
    }


if __name__ == "__main__":
    SIDECAR.write_text(json.dumps(build(), indent=2) + "\n")
    print(f"wrote {SIDECAR}")
