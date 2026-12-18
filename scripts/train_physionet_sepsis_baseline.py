"""Train and evaluate a patient-held-out PhysioNet 2019 sepsis baseline.

This is an ICU research experiment, not a wearable/ring model or a clinical tool.
Raw patient files remain under the ignored data/ directory. The held-out split is
patient-disjoint, but it is not an external hospital validation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "physionet_sepsis_2019"
MODEL_PATH = ROOT / "models" / "physionet_sepsis_icu_baseline.joblib"
REPORT_PATH = ROOT / "models" / "physionet_sepsis_icu_baseline_metrics.json"
LABEL = "SepsisLabel"
FEATURES = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "BUN",
    "Creatinine", "Glucose", "Lactate", "Potassium", "Hgb", "WBC",
    "Platelets", "Age", "Gender", "HospAdmTime", "ICULOS",
]
SEED = 2918


def patient_split(path: Path) -> str:
    # Deterministic assignment by file ID; no rows from a person cross splits.
    bucket = int(hashlib.sha256(path.stem.encode()).hexdigest()[:8], 16) % 10
    return "test" if bucket < 2 else "train"


def load_records() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    paths = sorted(DATA_ROOT.glob("training_set*/*.psv"))
    if not paths:
        raise SystemExit(
            "PhysioNet files not found. Place the 2019 challenge training_setA and "
            "training_setB directories under data/physionet_sepsis_2019/."
        )
    frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    splits: list[np.ndarray] = []
    patient_counts = {"train": 0, "test": 0}
    for path in paths:
        frame = pd.read_csv(path, sep="|", usecols=FEATURES + [LABEL])
        # The official label turns positive six hours before clinician-defined
        # onset and stays positive. Keep only the six hourly rows in that
        # prespecified early-warning interval; omit post-onset positive rows.
        y = frame[LABEL].fillna(0).astype("uint8").to_numpy()
        positive = np.flatnonzero(y == 1)
        if positive.size:
            stop = min(len(frame), positive[0] + 6)
            keep = np.r_[np.arange(positive[0]), np.arange(positive[0], stop)]
            frame = frame.iloc[keep].copy()
            y = y[keep]
        split = patient_split(path)
        patient_counts[split] += 1
        frames.append(frame[FEATURES].replace([np.inf, -np.inf], np.nan))
        labels.append(y)
        groups.append(np.full(len(frame), path.stem, dtype=object))
        splits.append(np.full(len(frame), split, dtype=object))
    X = pd.concat(frames, ignore_index=True)
    y_all = np.concatenate(labels)
    split_all = np.concatenate(splits)
    return X, y_all, split_all, np.concatenate(groups), patient_counts


def main() -> None:
    X, y, splits, _groups, patient_counts = load_records()
    train = splits == "train"
    test = splits == "test"
    if not y[train].any() or not y[test].any():
        raise SystemExit("The fixed patient-level split must contain both labels in both sets.")
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=2.0,
            random_state=SEED,
        ),
    )
    # Do not rebalance classes: that would distort the native event prevalence
    # and make the scores look like probabilities when they are not calibrated.
    model.fit(X.loc[train], y[train])
    scores = model.predict_proba(X.loc[test])[:, 1]
    prevalence = float(y[test].mean())
    prior_brier = prevalence * (1 - prevalence)
    report = {
        "model_id": "physionet-2019-sepsis-icu-baseline",
        "task": "predict the challenge SepsisLabel 6-hour early-warning window from current hourly ICU chart data",
        "dataset": "PhysioNet/Computing in Cardiology Challenge 2019 training set A and B",
        "source_url": "https://physionet.org/content/challenge-2019/1.0.0/",
        "split": "deterministic patient-level 80/20 holdout; no person appears in both sets; not external or site-held-out validation",
        "train_patients": patient_counts["train"],
        "test_patients": patient_counts["test"],
        "train_hourly_rows": int(train.sum()),
        "test_hourly_rows": int(test.sum()),
        "train_positive_rows": int(y[train].sum()),
        "test_positive_rows": int(y[test].sum()),
        "test_positive_prevalence": prevalence,
        "test_roc_auc": float(roc_auc_score(y[test], scores)),
        "test_average_precision": float(average_precision_score(y[test], scores)),
        "no_skill_average_precision": prevalence,
        "test_brier_score_uncalibrated": float(brier_score_loss(y[test], scores)),
        "no_skill_brier_reference": prior_brier,
        "features": FEATURES,
        "excluded": ["Unit1", "Unit2"],
        "probabilities_calibrated": False,
        "clinical_use": False,
        "ring_data": False,
        "notice": (
            "Research-only retrospective baseline. Inputs are ICU hospital chart data including labs, "
            "not ring measurements. The challenge label is a 6-hour early-warning window, not a new "
            "diagnosis. Patient holdout is internal to the public training data and does not establish "
            "clinical accuracy, transportability, or readiness for care decisions."
        ),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "features": FEATURES, "model_id": report["model_id"]}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"features", "excluded", "notice"}}, indent=2))
    print(f"Saved model: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Saved report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
