# Deep-learning model integration: ICU sepsis-label experiment

## Implemented model

Model 1 is a **PyTorch residual multilayer perceptron (ResMLP)**, a fully connected deep neural network. It accepts one 26-feature ICU chart row. The input path uses training-set median imputation, standardizes numeric values, and adds 26 missingness indicators, giving 52 network inputs. The selected network is `52 → Dense(128) + LayerNorm + GELU → 2 residual blocks (LayerNorm, Dense(256), GELU, dropout, Dense(128), skip connection) → Dense(64), GELU → Dense(1)`. A sigmoid converts the output logit into a raw 0–1 score. Training uses AdamW (learning rate 0.0005, weight decay 0.0001), weighted binary cross-entropy (positive weight 3), batch size 4,096, and five epochs. The positive weighting means the output is not a calibrated probability.

This is deep learning on **tabular ICU chart rows**, not a temporal ring-signal network. It scores the PhysioNet/Computing in Cardiology Challenge 2019 `SepsisLabel` early-warning window, defined as up to six hours before clinician-recorded sepsis onset. It does not diagnose sepsis or other diseases, identify infection source, or use ring telemetry. It is a supervised learning task because the training records have the dataset target labels.

## Data and evaluation

The source cohort has 40,336 patient files and about 1.55 million hourly rows. A deterministic 80/20 patient-level split uses 32,263 patients for training and 8,073 for held-out evaluation; no patient's rows cross the split. The MLP was trained for five epochs on the training patients and scored on 311,230 held-out rows. Results:

| Metric | PyTorch MLP | No-skill / reference | Meaning |
|---|---:|---:|---|
| ROC-AUC | 0.7785 | 0.500 reference | Ranking discrimination; not accuracy |
| Average precision | 0.0548 | 0.0116 positive prevalence | Precision-recall performance for a rare label |
| Brier score | 0.01231 | 0.01151 prevalence predictor | Lower is better; model remains uncalibrated |

We compared four deep-learning candidates on a patient-grouped inner validation cohort and selected the residual MLP by validation average precision. Its held-out average precision is 0.0548, below the previously measured 0.0601 from the original dense MLP. The classical histogram-gradient-boosting baseline on the same split scored ROC-AUC 0.8039, average precision 0.0689, and Brier score 0.01115, outperforming both neural candidates. A validation-chosen threshold targeting at least 50% recall yielded held-out precision 0.0505 at recall 0.457; this does not establish a useful clinical operating point. The model change did not improve precision, so the UI and presentation must describe the result honestly. These internal retrospective results are not clinical accuracy, external validation, or evidence that a ring detects sepsis.

## Inputs and missing data

The 26 accepted features are `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `EtCO2`, `BaseExcess`, `HCO3`, `FiO2`, `pH`, `PaCO2`, `SaO2`, `BUN`, `Creatinine`, `Glucose`, `Lactate`, `Potassium`, `Hgb`, `WBC`, `Platelets`, `Age`, `Gender`, `HospAdmTime`, and `ICULOS`. The form accepts one row and requires at least three observed numeric fields, including a vital sign. Preprocessing parameters are fit on training rows only. Missing fields are replaced by training-set medians and separately marked with missingness indicators.

## Why ICU is a proxy and not ring evidence

The project does not have reliable ring measurements paired with clinically confirmed disease outcomes. ICU data have hospital measurements and laboratory tests a consumer ring cannot provide, and ICU patients differ from everyday ring wearers. The model therefore demonstrates a deep-learning pipeline on an available disease-related target; it does not show that the proposed ring measures or detects sepsis. A ring-based study needs long-term participant ring sequences, reference measurements, confirmed outcomes, participant-held-out evaluation, calibration, and independent external validation.

## Reproduction and API

Install dependencies from `requirements-model.txt`, then run:

```bash
python scripts/train_physionet_sepsis_mlp.py
```

The script writes `models/physionet_sepsis_icu_mlp.pt` and aggregate metrics to `models/physionet_sepsis_icu_mlp_metrics.json`. Training and inference use PyTorch. The raw dataset remains under the ignored local `data/` directory.

- `GET /api/models/icu-sepsis/status` reports artifact readiness and MLP evaluation metrics.
- `POST /api/models/icu-sepsis/predict` accepts `{"record":{"HR":88,"O2Sat":97,"Resp":18}}` and returns an uncalibrated score, observed/imputed counts, and a research-only notice.

The interface stores only run time and the aggregate score in browser-local history. Do not enter identifiable or live patient data. This research prototype is not secured for clinical records or medical decisions.
