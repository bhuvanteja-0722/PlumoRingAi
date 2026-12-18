# Model integration: ICU sepsis research baseline

Model 1 now runs on one named row of ordinary ICU chart data. The interactive page does not use the former ring-style telemetry sliders, activity label, or hand-written pulmonary pattern rules. A legacy telemetry adapter and artifact may remain in the repository for reproducibility, but they are not called by the Model 1 interface.

## What it models

The saved histogram-gradient-boosting pipeline was trained on PhysioNet/Computing in Cardiology Challenge 2019 training sets A and B. Its sole target is the dataset's `SepsisLabel` early-warning window (up to six hours before the clinician-defined onset). Sepsis is life-threatening organ dysfunction caused by a dysregulated response to infection. The model does not identify the infection source and does not classify asthma, COPD, pneumonia, bronchitis, sleep apnea, or other diseases. It is not a diagnostic tool.

The inference API accepts the dataset's 26 chart features by name: `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `EtCO2`, `BaseExcess`, `HCO3`, `FiO2`, `pH`, `PaCO2`, `SaO2`, `BUN`, `Creatinine`, `Glucose`, `Lactate`, `Potassium`, `Hgb`, `WBC`, `Platelets`, `Age`, `Gender`, `HospAdmTime`, and `ICULOS`. Enter values from a single hourly record using the dataset's units. At least three values, including at least one vital sign, are required. Blank fields receive the pipeline's training-set median imputation; the response reports how many values were observed/imputed. Broad bounds catch obvious unit or entry errors.

The returned scalar is an **uncalibrated model score**, not a probability, diagnosis, severity, alert, or clinical threshold. The UI deliberately does not turn it into a disease name or care recommendation.

## Why ICU data are used, and why they do not validate the ring

The project does not have reliable ring measurements linked to clinically confirmed disease outcomes. This experiment uses ICU records to demonstrate a supervised model with a real disease-related dataset label. ICU charts include hospital measurements and laboratory tests unavailable from the proposed consumer ring; patients are also critically ill and are unlike everyday ring wearers. Therefore this model cannot establish what the ring can measure or detect. A credible ring-based disease study would need many participants wearing the device for extended periods, reliable reference measurements, clinically confirmed outcomes, and patient-held-out and external validation.

## Existing internal evaluation

A deterministic patient-level 80/20 split held out 8,073 people (311,230 hourly rows; 1.16% positive-label prevalence). ROC-AUC was 0.804 and average precision 0.0689 versus a 0.0116 prevalence baseline. The uncalibrated Brier score was 0.01115 versus 0.01151 for a constant-prevalence reference. Average precision remains low, the split is internal to the challenge training cohort, and no independent hospital validation or calibration is available. These metrics do not establish clinical accuracy.

## API

- `GET /api/models/icu-sepsis/status` returns artifact readiness, the target, feature names, and aggregate evaluation metrics.
- `POST /api/models/icu-sepsis/predict` accepts `{"record":{"HR":88,"O2Sat":97,"Resp":18}}`; field names must match the dataset exactly. It returns an uncalibrated `raw_score`, observed/imputed field counts, and a limitation notice.

Inference is loaded lazily from `models/physionet_sepsis_icu_baseline.joblib`. Train or reproduce it with `python scripts/train_physionet_sepsis_baseline.py` after installing `requirements-model.txt` and placing the licensed challenge files under `data/physionet_sepsis_2019/training_setA/` and `training_setB/`. The raw data directory is ignored by Git.

The app stores only the run timestamp and aggregate score in browser-local history. It does not persist entered chart values or attach them to assistant chat. Do not enter identifiable or live patient data; this research prototype is not secured for clinical records.
