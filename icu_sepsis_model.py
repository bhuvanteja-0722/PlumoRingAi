"""Inference adapter for the saved PhysioNet 2019 ICU sepsis baseline.

Research-only: this predicts the dataset's early-warning label, not a diagnosis.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from icu_sepsis_network import build_network

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "physionet_sepsis_icu_mlp.pt"
METRICS_PATH = ROOT / "models" / "physionet_sepsis_icu_mlp_metrics.json"
FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "BUN",
    "Creatinine", "Glucose", "Lactate", "Potassium", "Hgb", "WBC",
    "Platelets", "Age", "Gender", "HospAdmTime", "ICULOS",
]
BOUNDS = {
    "HR": (0, 300), "O2Sat": (0, 100), "Temp": (25, 45), "SBP": (0, 300),
    "MAP": (0, 250), "DBP": (0, 200), "Resp": (0, 100), "EtCO2": (0, 150),
    "BaseExcess": (-50, 50), "HCO3": (0, 100), "FiO2": (0, 1), "pH": (6, 8),
    "PaCO2": (0, 200), "SaO2": (0, 100), "BUN": (0, 500), "Creatinine": (0, 50),
    "Glucose": (0, 2000), "Lactate": (0, 50), "Potassium": (0, 20), "Hgb": (0, 30),
    "WBC": (0, 500), "Platelets": (0, 5000), "Age": (0, 120), "Gender": (0, 1),
    "HospAdmTime": (-10000, 1000), "ICULOS": (0, 10000),
}
_model: Any = None
_preprocessing: dict[str, np.ndarray] | None = None


def status() -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    try:
        import json
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {
        "model_id": "physionet-2019-sepsis-icu-mlp",
        "model_type": "PyTorch multilayer perceptron (deep neural network)",
        "architecture": metrics.get("architecture"),
        "ready": MODEL_PATH.is_file(),
        "target": "PhysioNet 2019 SepsisLabel early-warning window (up to 6 hours before clinician-defined onset)",
        "input_features": FEATURES,
        "metrics": {key: metrics.get(key) for key in (
            "train_patients", "test_patients", "train_hourly_rows", "test_hourly_rows",
            "test_positive_prevalence", "test_roc_auc", "test_average_precision",
            "no_skill_average_precision", "test_brier_score_uncalibrated", "no_skill_brier_reference",
        )},
        "notice": "Research only. Uncalibrated score; no diagnosis, medical alert, or clinical-use threshold.",
    }


def validate_record(record: Any) -> dict[str, float]:
    if not isinstance(record, dict):
        raise ValueError("Provide one ICU chart record as a JSON object of named numeric fields.")
    unknown = sorted(set(record) - set(FEATURES))
    if unknown:
        raise ValueError("Unsupported fields: " + ", ".join(unknown) + ". Use ICU chart fields only.")
    values: dict[str, float] = {}
    for key, raw in record.items():
        if raw is None or raw == "":
            continue
        if isinstance(raw, bool):
            raise ValueError(f"{key} must be a finite number or left blank.")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a finite number or left blank.") from None
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite.")
        low, high = BOUNDS[key]
        if not low <= value <= high:
            raise ValueError(f"{key} is outside this demo's broad input bounds ({low} to {high}). Check the value and units.")
        if key == "Gender" and value not in (0, 1):
            raise ValueError("Gender must use the dataset's coded value 0 or 1.")
        values[key] = value
    if not values:
        raise ValueError("Enter at least one observed ICU chart value. Blank fields use training-set median imputation.")
    if not any(key in values for key in ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp")):
        raise ValueError("Enter at least one observed vital sign as well as any available ICU laboratory values.")
    if len(values) < 3:
        raise ValueError("Enter at least three observed values from the same ICU chart row. Blank fields are imputed from training medians.")
    return values


def predict(record: Any) -> dict[str, Any]:
    global _model, _preprocessing
    values = validate_record(record)
    if _model is None:
        if not MODEL_PATH.is_file():
            raise RuntimeError("Saved ICU sepsis model is missing. Run scripts/train_physionet_sepsis_baseline.py with the dataset installed.")
        artifact = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        if not isinstance(artifact, dict) or artifact.get("features") != FEATURES or not isinstance(artifact.get("state_dict"), dict):
            raise RuntimeError("Saved neural-network artifact does not match the ICU feature contract.")
        architecture_config = artifact.get("architecture_config") or {
            "architecture": "dense_mlp", "hidden_sizes": [64, 32], "dropout": 0.15,
        }
        _model = build_network(architecture_config, input_size=len(FEATURES) * 2)
        _model.load_state_dict(artifact["state_dict"])
        _model.eval()
        _preprocessing = {
            key: np.asarray(artifact[key], dtype=np.float32)
            for key in ("medians", "means", "scales")
        }
    row = np.asarray([[values.get(feature, np.nan) for feature in FEATURES]], dtype=np.float32)
    missing = ~np.isfinite(row)
    row = np.where(missing, _preprocessing["medians"], row)
    row = (row - _preprocessing["means"]) / _preprocessing["scales"]
    row = np.concatenate((row, missing.astype(np.float32)), axis=1)
    with torch.no_grad():
        score = float(torch.sigmoid(_model(torch.from_numpy(row))).item())
    return {
        "model_id": "physionet-2019-sepsis-icu-mlp",
        "model_type": "PyTorch multilayer perceptron (deep neural network)",
        "target": "PhysioNet 2019 SepsisLabel early-warning window",
        "raw_score": score,
        "score_type": "uncalibrated model score; not a probability",
        "observed_fields": sorted(values),
        "observed_count": len(values),
        "imputed_count": len(FEATURES) - len(values),
        "notice": "This score ranks the dataset label only. It is not calibrated, a diagnosis, a warning threshold, or a care recommendation.",
    }
