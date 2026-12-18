# PlumoRing AI

**Interactive deep-learning research workspace and smart-ring design concept**

PlumoRing AI brings together an educational neural-network demonstration, a visual wearable concept, and an evidence catalogue. Explore an ICU chart-row model, inspect its architecture, and review how separate public studies relate to the proposed ring.

> **Research prototype.** The live model produces an uncalibrated score for a retrospective ICU sepsis-label window. It cannot diagnose sepsis, guide care, or establish that the proposed ring detects disease. The ring renders are design concepts.

## Contents

- [Explore the application](#explore-the-application)
- [Run locally](#run-locally)
- [Deep-learning architecture](#deep-learning-architecture)
- [Model inputs and outputs](#model-inputs-and-outputs)
- [Recorded evaluation results](#recorded-evaluation-results)
- [Research studies](#research-studies)
- [Assistant and local settings](#assistant-and-local-settings)
- [Application API](#application-api)
- [Reproduce research](#reproduce-research)
- [Project files](#project-files)
- [Presentation and report](#presentation-and-report)
- [Limitations and next steps](#limitations-and-next-steps)
- [References](#references)

## Explore the application

| Page | What to explore |
| --- | --- |
| Check & chat | Enter a de-identified example ICU chart row, review field guidance, run the model, and inspect the score and missing-field count. |
| Ring & anatomy | Explore eight visual finishes and the interactive ring and anatomical concept scenes. |
| Study data | Review study populations, signals, targets, methods, results, and evidence limits. |
| Deep Learning Lab | Build the animated network in stages, inspect layers, and explore the training demonstration and recorded model comparisons. |

The local server opens these pages using query parameters. Start the server before using the local page links shown below.

- Check & chat — `http://127.0.0.1:5000/?page=check`
- Ring & anatomy — `http://127.0.0.1:5000/?page=marketing`
- Study data — `http://127.0.0.1:5000/?page=study`
- Deep Learning Lab — `http://127.0.0.1:5000/?page=model`

### Interface preview

![Check and chat interface](deliverables/assets/website_check_chat.png)

*Figure 1.1.1 — The chart-entry and result workspace. The form groups fields and provides reference information.*

![Ring and anatomy interface](deliverables/assets/website_ring_anatomy.png)

*Figure 1.2.1 — Interactive concept presentation of the ring and anatomical illustration.*

![Study data interface](deliverables/assets/website_study_data.png)

*Figure 1.3.1 — Research catalogue for reviewing the available evidence.*

## Run locally

Use Python 3 in a terminal. A virtual environment keeps project dependencies separate from other installations.

```bash
git clone https://github.com/bhuvanteja-0722/PlumoRingAi.git
cd PlumoRingAi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-model.txt
python server.py
```

Open **http://127.0.0.1:5000** in your browser. Stop the server with `Ctrl+C`.

On Windows PowerShell, create and activate the environment with the following commands before installing dependencies.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The dependency installation includes PyTorch and TensorFlow and can take several minutes. The saved ICU model is included in `models/`. Raw research datasets are only needed for reproducing training or study evaluations.

### Quick demonstration

1. Open **Check & chat** and enter example values in the displayed units.
2. Provide at least three numeric fields, including one vital sign. Leave unavailable fields blank.
3. Run the ICU model and review the raw score, observed fields, and imputed fields.
4. Open **Deep Learning Lab**, select **Grow network**, and inspect the layers.
5. Visit **Study data** to compare the separate research tracks and their limitations.

An illustrative input row for the software demonstration appears below. It is synthetic and has no known clinical outcome.

| Field | Example value | Unit |
| --- | ---: | --- |
| HR | 120 | beats/min |
| O2Sat | 90 | % |
| Temp | 39 | °C |
| SBP | 90 | mmHg |
| MAP | 70 | mmHg |
| DBP | 60 | mmHg |
| Resp | 28 | breaths/min |
| EtCO2 | 30 | mmHg |

The remaining 18 fields are left blank. The output depends on the saved model and preprocessing. A higher raw score does not establish disease presence.

## Deep-learning architecture

The live model is a **PyTorch residual multilayer perceptron**, trained on tabular ICU chart rows from the PhysioNet/Computing in Cardiology Challenge 2019 dataset. It learns a supervised relationship between available chart features and the dataset's `SepsisLabel` target.

```mermaid
flowchart LR
    A["26 chart fields"] --> B["Training-median imputation"]
    A --> C["26 missingness flags"]
    B --> D["Standardize values"]
    D --> E["52 inputs"]
    C --> E
    E --> F["128-unit stem<br/>LayerNorm + GELU"]
    F --> G["Residual block 1"]
    G --> H["Residual block 2"]
    H --> I["64-unit head<br/>GELU + dropout"]
    I --> J["1 logit"]
    J --> K["Sigmoid<br/>raw score"]
```

*Figure 2.1.1 — Data flow from chart fields to the raw classifier output.*

| Component | Role |
| --- | --- |
| Median imputation | Fills unavailable values using medians calculated from training data. |
| Missingness flags | Tell the network which of the 26 values were absent. |
| Standardization | Scales numerical values using training-set statistics. |
| Stem | Projects 52 inputs into a 128-dimensional representation with normalization and GELU. |
| Residual blocks | Each block uses a 256-unit intermediate layer, GELU, dropout, a projection to 128 units, and a skip connection. |
| Output head | Uses a 64-unit hidden layer and one output logit. |
| Sigmoid | Maps the logit to a raw value between 0 and 1. |

Training used AdamW, a learning rate of 0.0005, weight decay of 0.0001, batch size 4,096, five epochs, and weighted binary cross-entropy with positive weight 3. Dropout helps regularize training. Skip connections allow each block to preserve and refine its input representation.

The lab's animated diagram represents the architecture. Its toy training interaction illustrates gradient descent and is independent of the saved model. See [Model integration](MODEL_INTEGRATION.md) for the implementation details.

## Model inputs and outputs

The form accepts a single chart row with these 26 fields.

| Group | Fields |
| --- | --- |
| Vital signs | `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `EtCO2` |
| Blood gas and chemistry | `BaseExcess`, `HCO3`, `FiO2`, `pH`, `PaCO2`, `SaO2` |
| Blood tests | `BUN`, `Creatinine`, `Glucose`, `Lactate`, `Potassium`, `Hgb`, `WBC`, `Platelets` |
| Demographics and timing | `Age`, `Gender`, `HospAdmTime`, `ICULOS` |

The application checks input values against broad demo bounds and requires at least three numeric fields including one vital sign. Typical reference ranges shown in the interface are orientation examples and differ from input bounds. The result reports the number of observed and imputed fields.

The challenge target marks a defined early-warning window up to six hours before recorded sepsis onset. The output is an **uncalibrated classifier score**. For example, 0.20 does not mean a 20% chance of sepsis. No clinical threshold has been validated. The model cannot determine whether a person has sepsis, identify an infection source, or assess other diseases.

## Recorded evaluation results

The source cohort contains 40,336 patient files and approximately 1.55 million hourly rows. The patient-level split used 32,263 training patients and 8,073 held-out patients, with 311,230 held-out rows. Rows from the same patient remain in one split.

| Model | ROC-AUC | Average precision | Brier score |
| --- | ---: | ---: | ---: |
| Residual MLP, live model | 0.779 | 0.0548 | 0.01231 |
| Earlier dense MLP | 0.775 | 0.0601 | See saved metrics |
| Histogram gradient boosting | 0.804 | 0.0689 | 0.01115 |
| Constant prevalence reference | 0.500 | 0.0116 | 0.01151 |

ROC-AUC measures ranking discrimination. Average precision summarizes the precision-recall curve and should be read alongside the rare positive-label prevalence. Lower Brier scores are better. The residual MLP was selected among neural candidates using an inner validation cohort. Its held-out average precision was lower than both comparison models.

These are retrospective internal results. External hospital validation, calibration, and a clinically useful operating threshold remain unestablished. Full recorded metrics are available in [models](models/) and [Model integration](MODEL_INTEGRATION.md).

## Research studies

Each study addresses its own task. The datasets use different sensors, populations, labels, and evaluation methods.

| Study | Task and findings | Main limitation |
| --- | --- | --- |
| TOLIFE | Seven-day COPD exacerbation forecasting using daily indices. Grouped comparisons showed limited average precision relative to prevalence. | Participants already had COPD. The proposed ring was not studied. |
| COPD PPG | Participant-held-out comparison across six people, four with COPD and two controls. | Too few independent participants for dependable classification. |
| HealthRing | Ring PPG and motion for vital-sign estimation. Partial analysis reported respiratory-rate MAE of 2.99 and 3.48 breaths/min for two rings. | Recovered archive was incomplete. No pulmonary diagnosis labels. |
| BIDMC | PPG-based respiratory-rate estimation across 53 ICU recordings. Nested participant-held-out MAE was 1.77 breaths/min. | Transfer to HealthRing did not beat the mean baseline. |
| AAMOS-00 | Retrospective weekly asthma-worsening classification using wearable summaries. | Small positive cohort and low sensitivity. |
| OSASUD | PPG event-window classification using sleep-study annotations. Grouped comparison reached ROC-AUC 0.780 and AP 0.633. | Exploratory model selection can make estimates optimistic. Event windows do not establish sleep-apnea diagnosis. |
| PhysioNet 2019 | ICU chart-row sepsis-label experiment using the live residual MLP. | Internal evaluation only. Hospital chart fields do not establish ring performance. |

See [Dataset plan](DATASET_PLAN.md) for study-specific methods, results, and source information. MAE means mean absolute error. The HealthRing analysis recovered 29 participants and 3,497 windows from the available archive.

## Assistant and local settings

The assistant can explain example readings and the research model. The local reference mode works without a provider key. Optional hosted providers can be configured using a local `.env` file copied from `.env.example`.

```bash
cp .env.example .env
```

Set `AI_PROVIDER` to `auto` and configure your own `NVIDIA_API_KEY` or `OPENAI_API_KEY`. The example file lists the corresponding model settings. Restart the server after changing configuration. Provider availability and language support depend on the configured service.

The application can attach the current example chart row and corresponding model output to assistant requests. Hosted requests send that context to the selected provider. Browser-local history and chat can be reviewed or cleared in the interface. Use synthetic, de-identified examples only. Never put real patient records or API keys into the repository.

## Application API

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Application status |
| GET | `/api/assistant/status` | Assistant configuration status |
| GET | `/api/models/icu-sepsis/status` | Model readiness and recorded evaluation |
| POST | `/api/models/icu-sepsis/predict` | Score an example chart row |
| POST | `/api/assistant/chat` | Send an educational chat request |
| POST | `/api/assistant/insights` | Request reading explanations |
| GET | `/api/pulmonary/metrics` | Research metrics |
| GET | `/api/pulmonary/research-snapshot` | Research catalogue snapshot |

Example local prediction request

```bash
curl -X POST http://127.0.0.1:5000/api/models/icu-sepsis/predict \
  -H 'Content-Type: application/json' \
  -d '{"record":{"HR":88,"O2Sat":97,"Resp":18}}'
```

The response includes the raw score and observed/imputed counts when the input is accepted. This endpoint is intended for the local educational prototype.

## Reproduce research

Raw datasets are excluded from Git. Obtain the relevant data from the original providers and follow their access and usage terms. For the ICU experiments, place the challenge patient files under `data/physionet_sepsis_2019/training_setA/` and `training_setB/`.

```bash
python scripts/train_physionet_sepsis_mlp.py
python scripts/train_physionet_sepsis_baseline.py
```

The MLP training script writes the PyTorch model and aggregate metrics in `models/`. Training can take substantially longer than running the application.

Other evaluation scripts are available in [scripts](scripts/).

| Script | Study |
| --- | --- |
| `evaluate_tolife_personalized_trend.py` | Personalized TOLIFE trends |
| `analyze_tolife_clinical_associations.py` | TOLIFE clinical associations |
| `evaluate_copd_ppg_subject_holdout.py` | COPD PPG participant-held-out comparison |
| `evaluate_healthring_ring_vitals.py` | Ring vital-sign estimation |
| `evaluate_bidmc_ppg_respiratory_rate.py` | BIDMC respiratory-rate estimation |
| `evaluate_aamos_asthma_worsening.py` | Asthma worsening |
| `evaluate_osasud_ppg_events.py` | Sleep breathing-event windows |
| `run_product_validation.py` | Product validation workflow |

## Project files

```text
PlumoRingAi/
├── index.html                     # Interactive application
├── responsive.css                 # Responsive interface styles
├── pages.css                      # Additional page styles
├── server.py                      # Flask application and API
├── icu_sepsis_model.py            # Model input and inference
├── icu_sepsis_network.py          # PyTorch network definition
├── telemetry_state_model.py       # Separate telemetry demonstration
├── models/                        # Saved models and aggregate metrics
├── assets/                        # Visual assets and 3D scenes
├── scripts/                       # Training and research evaluation
├── deliverables/                  # Report, slides, speech and test workbook
├── DATASET_PLAN.md                # Research catalogue and evidence
├── MODEL_INTEGRATION.md           # ICU model methods and results
└── requirements-model.txt         # Python dependencies
```

## Presentation and report

The [deliverables folder](deliverables/) contains the project and marketing presentations, written report, speaking notes, and recorded input-testing workbook.

- [Project report PDF](deliverables/PlumoRingAI_Project_Report.pdf) · [Word document](deliverables/PlumoRingAI_Project_Report.docx)
- [Project presentation PPTX](deliverables/PlumoRingAI_Project_Deck.pptx) · [PDF](deliverables/PlumoRingAI_Project_Deck.pdf)
- [Marketing presentation PPTX](deliverables/PlumoRingAI_Marketing_Deck.pptx) · [PDF](deliverables/PlumoRingAI_Marketing_Deck.pdf)
- [Presentation speech and viva questions](deliverables/PlumoRingAI_Presentation_Speech_and_Viva.md)
- [100-input test report workbook](deliverables/PlumoRingAI_Test_Report_100_Inputs.xlsx)

## Limitations and next steps

The project demonstrates a working educational model and an interactive product concept. It has no validated ring-based disease detector. ICU measurements include laboratory tests unavailable from a consumer ring. Missing values and differences between populations can change model behavior.

A future study would need longitudinal ring recordings paired with independent clinical reference measurements and confirmed outcomes. Evaluate on participants excluded from training, reserve an independent external cohort, assess calibration and subgroup performance, and establish a clinically reviewed operating point before considering clinical use.

## References

- [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) — ICU sepsis-label data and task definition.
- [TOLIFE dataset](https://zenodo.org/records/23263785) — longitudinal COPD research.
- [COPD PPG dataset](https://zenodo.org/records/18109876) — small participant-level PPG release.
- [HealthRing study](https://www.nature.com/articles/s41597-026-07289-x) — ring signals and reference vital signs.
- [BIDMC PPG and Respiration Dataset](https://physionet.org/content/bidmc/1.0.0/) — respiratory-rate reference data.
- [AAMOS-00](https://datashare.ed.ac.uk/items/8478e384-fd1b-4a37-9555-0c6e1218e90b) — asthma monitoring data.
- [OSASUD study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018698/) — sleep breathing-event annotations.
- [CDC sepsis overview](https://www.cdc.gov/sepsis/about/) — general information about sepsis.

## Project guidance

PlumoRing AI is intended for academic demonstration and research exploration. The guide is Shruthi K R, Assistant Professor. The project materials are included in the report and presentation links above.
