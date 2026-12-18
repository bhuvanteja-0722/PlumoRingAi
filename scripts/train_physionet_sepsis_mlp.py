"""Tune and train deep tabular networks on PhysioNet 2019 ICU sepsis rows.

Candidate selection uses only a patient-grouped inner validation split. The fixed
patient-held-out cohort is evaluated once after selecting the network family.
This research experiment is not ring-based or intended for clinical decisions.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from train_physionet_sepsis_baseline import FEATURES, load_records  # noqa: E402
from icu_sepsis_network import build_network  # noqa: E402

MODEL_PATH = ROOT / "models" / "physionet_sepsis_icu_mlp.pt"
METRICS_PATH = ROOT / "models" / "physionet_sepsis_icu_mlp_metrics.json"
SEED = 2918
TUNE_EPOCHS = 4
FINAL_EPOCHS = 5
BATCH_SIZE = 4096

CANDIDATES: list[dict[str, Any]] = [
    {"name": "Dense MLP 64-32 (previous baseline)", "architecture": "dense_mlp", "hidden_sizes": [64, 32], "dropout": 0.15, "pos_weight": 10.0},
    {"name": "Dense MLP 128-64-32", "architecture": "dense_mlp", "hidden_sizes": [128, 64, 32], "dropout": 0.20, "pos_weight": 5.0},
    {"name": "Residual MLP width 64", "architecture": "residual_mlp", "width": 64, "blocks": 2, "dropout": 0.20, "pos_weight": 5.0},
    {"name": "Residual MLP width 128", "architecture": "residual_mlp", "width": 128, "blocks": 2, "dropout": 0.25, "pos_weight": 3.0},
]


def validation_patient(patient_id: str) -> bool:
    digest = hashlib.sha256(("inner-validation:" + patient_id).encode()).hexdigest()
    return int(digest[:8], 16) % 10 == 0


def fit_preprocessor(frame, fit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = frame.loc[fit_mask, FEATURES].to_numpy(dtype=np.float32)
    missing = ~np.isfinite(values)
    medians = np.nanmedian(values, axis=0).astype(np.float32)
    medians[~np.isfinite(medians)] = 0
    imputed = np.where(missing, medians, values)
    means = imputed.mean(axis=0).astype(np.float32)
    scales = imputed.std(axis=0).astype(np.float32)
    scales[scales < 1e-6] = 1
    return medians, means, scales


def transform(frame, mask: np.ndarray, medians: np.ndarray, means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    values = frame.loc[mask, FEATURES].to_numpy(dtype=np.float32)
    missing = ~np.isfinite(values)
    values = np.where(missing, medians, values)
    normalized = (values - means) / scales
    return np.ascontiguousarray(np.concatenate((normalized, missing.astype(np.float32)), axis=1), dtype=np.float32)


def train_network(config: dict[str, Any], x: np.ndarray, y: np.ndarray, epochs: int, device: torch.device, seed: int) -> tuple[torch.nn.Module, list[float]]:
    torch.manual_seed(seed)
    model = build_network(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(config["pos_weight"]), device=device))
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    losses: list[float] = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch_y)
            seen += len(batch_y)
        epoch_loss = total_loss / seen
        losses.append(epoch_loss)
        print(f"{config['name']} · epoch {epoch + 1}/{epochs} · weighted BCE {epoch_loss:.5f}", flush=True)
    return model, losses


def predict_scores(model: torch.nn.Module, values: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(values), 16384):
            batch = torch.from_numpy(values[start:start + 16384]).to(device)
            outputs.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    frame, labels, splits, groups, patient_counts = load_records()
    outer_train = splits == "train"
    outer_test = splits == "test"
    inner_validation = outer_train & np.fromiter((validation_patient(str(group)) for group in groups), dtype=bool, count=len(groups))
    inner_fit = outer_train & ~inner_validation
    if not labels[inner_fit].any() or not labels[inner_validation].any() or not labels[outer_test].any():
        raise SystemExit("Patient-grouped train, validation, and held-out partitions must contain positive labels.")

    # The inner validation cohort is used only for choosing among neural models.
    tune_medians, tune_means, tune_scales = fit_preprocessor(frame, inner_fit)
    x_fit = transform(frame, inner_fit, tune_medians, tune_means, tune_scales)
    x_val = transform(frame, inner_validation, tune_medians, tune_means, tune_scales)
    y_fit = labels[inner_fit].astype(np.float32)
    y_val = labels[inner_validation].astype(np.uint8)
    validation_results: list[dict[str, Any]] = []
    for index, config in enumerate(CANDIDATES):
        model, _ = train_network(config, x_fit, y_fit, TUNE_EPOCHS, device, SEED + index)
        scores = predict_scores(model, x_val, device)
        ap = float(average_precision_score(y_val, scores))
        validation_results.append({"name": config["name"], "average_precision": ap, "positive_prevalence": float(y_val.mean()), "config": config})
        print(f"validation · {config['name']} · average precision {ap:.5f}", flush=True)
        del model
    best_result = max(validation_results, key=lambda result: result["average_precision"])
    best_config = best_result["config"]
    del x_fit, x_val, y_fit, y_val

    # Refit preprocessing and the selected network on all outer-training patients.
    medians, means, scales = fit_preprocessor(frame, outer_train)
    x_train = transform(frame, outer_train, medians, means, scales)
    x_test = transform(frame, outer_test, medians, means, scales)
    y_train = labels[outer_train].astype(np.float32)
    y_test = labels[outer_test].astype(np.uint8)
    final_model, final_losses = train_network(best_config, x_train, y_train, FINAL_EPOCHS, device, SEED)
    test_scores = predict_scores(final_model, x_test, device)
    prevalence = float(y_test.mean())

    # Report precision at a validation-selected 50% recall operating point. This
    # threshold is descriptive only and is not exposed as a clinical cutoff.
    val_model, _ = train_network(best_config, transform(frame, inner_fit, tune_medians, tune_means, tune_scales), labels[inner_fit].astype(np.float32), TUNE_EPOCHS, device, SEED)
    val_scores = predict_scores(val_model, transform(frame, inner_validation, tune_medians, tune_means, tune_scales), device)
    precision_curve, recall_curve, thresholds = precision_recall_curve(labels[inner_validation].astype(np.uint8), val_scores)
    eligible = np.flatnonzero(recall_curve[:-1] >= 0.50)
    if eligible.size:
        chosen_idx = eligible[np.argmax(precision_curve[:-1][eligible])]
        chosen_threshold = float(thresholds[chosen_idx])
        predicted_positive = test_scores >= chosen_threshold
        test_precision_at_threshold = float(labels[outer_test][predicted_positive].mean()) if predicted_positive.any() else 0.0
        test_recall_at_threshold = float(labels[outer_test][predicted_positive].sum() / max(1, labels[outer_test].sum()))
    else:
        chosen_threshold = None
        test_precision_at_threshold = None
        test_recall_at_threshold = None

    architecture = (f"Residual MLP · {best_config['width']}-unit stem · {best_config['blocks']} residual blocks"
                    if best_config["architecture"] == "residual_mlp"
                    else "Dense MLP · " + "-".join(str(x) for x in best_config["hidden_sizes"]) + " hidden units")
    report = {
        "model_id": "physionet-2019-sepsis-icu-mlp",
        "model_type": "PyTorch deep neural network for tabular ICU chart data",
        "architecture": architecture,
        "architecture_config": best_config,
        "dataset": "PhysioNet/Computing in Cardiology Challenge 2019 training set A and B",
        "target": "challenge SepsisLabel six-hour early-warning window",
        "split": "deterministic patient-level outer 80/20 holdout; inner patient-grouped validation drawn only from outer training patients",
        "train_patients": patient_counts["train"],
        "test_patients": patient_counts["test"],
        "train_hourly_rows": int(outer_train.sum()),
        "test_hourly_rows": int(outer_test.sum()),
        "inner_validation_hourly_rows": int(inner_validation.sum()),
        "inner_validation_average_precision": best_result["average_precision"],
        "candidate_validation_results": validation_results,
        "test_positive_prevalence": prevalence,
        "test_roc_auc": float(roc_auc_score(y_test, test_scores)),
        "test_average_precision": float(average_precision_score(y_test, test_scores)),
        "no_skill_average_precision": prevalence,
        "test_brier_score_uncalibrated": float(brier_score_loss(y_test, test_scores)),
        "no_skill_brier_reference": float(prevalence * (1 - prevalence)),
        "training_weighted_bce_by_epoch": final_losses,
        "epochs": FINAL_EPOCHS,
        "tuning_epochs": TUNE_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW, learning rate 0.0005, weight decay 0.0001",
        "loss": f"BCEWithLogitsLoss with positive weight {best_config['pos_weight']}; raw outputs are not calibrated probabilities",
        "validation_threshold_at_recall_50": chosen_threshold,
        "heldout_precision_at_validation_threshold": test_precision_at_threshold,
        "heldout_recall_at_validation_threshold": test_recall_at_threshold,
        "device": str(device),
        "features": FEATURES,
        "probabilities_calibrated": False,
        "clinical_use": False,
        "ring_data": False,
        "notice": "Research-only ICU chart model. The threshold precision is a retrospective descriptive metric, not a clinical cutoff. Not a ring model, diagnosis, calibrated probability, alert, or care recommendation.",
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save({
        "state_dict": {key: value.detach().cpu() for key, value in final_model.state_dict().items()},
        "features": FEATURES,
        "medians": medians.tolist(),
        "means": means.tolist(),
        "scales": scales.tolist(),
        "architecture_config": best_config,
        "model_id": report["model_id"],
    }, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "model_type", "architecture", "train_patients", "test_patients",
        "test_positive_prevalence", "test_roc_auc", "test_average_precision",
        "no_skill_average_precision", "test_brier_score_uncalibrated",
        "validation_threshold_at_recall_50", "heldout_precision_at_validation_threshold",
        "heldout_recall_at_validation_threshold", "device",
    )}, indent=2))
    print(f"Saved neural model: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Saved evaluation: {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
