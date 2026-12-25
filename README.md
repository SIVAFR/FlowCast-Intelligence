# FlowCast — AI-Powered Traffic Intelligence

An AI-powered traffic forecasting and corridor analytics system designed to analyse historical traffic patterns, predict future road conditions, and support congestion intelligence.

FlowCast combines data engineering, feature engineering, classical machine learning, deep learning, model evaluation, prediction intervals, and an interactive Streamlit dashboard.

**Project status:** Completed AI research and engineering project. Traffic-volume forecasting meets its PRD target. Congestion classification and accident-risk prediction did not reach their original targets despite extensive experimentation. These outcomes are documented as final technical limitations.

------

## Table of Contents

1. Project Overview
2. Objectives
3. System Architecture
4. Dataset
5. Data Processing and Quality
6. Feature Engineering
7. Machine Learning Experiments
8. Final Model Results
9. Why Two Model Targets Were Not Reached
10. Dashboard
11. Project Structure
12. Installation
13. Running the Application
14. Pipeline Execution
15. Testing and Verification
16. PRD Traceability
17. Known Limitations
18. Reproducibility and Safety

---

## 1. Project Overview

Traffic congestion and road accidents create significant challenges for urban transportation systems.

FlowCast explores how historical traffic sensor observations, weather conditions, calendar information, and road-level patterns can be used to forecast traffic conditions.

The system focuses on:

- Traffic-volume forecasting.
- Average-speed forecasting.
- Travel-time forecasting.
- Four-class congestion classification.
- Road-segment accident-risk estimation.
- Historical traffic analysis.
- Model evaluation and comparison.
- Prediction confidence and uncertainty analysis.
- Data upload, controlled training, and report generation.

The project uses a Northline Corridor dataset containing 25 road segments and 30-minute observations from January to May 2025.

**Important:** FlowCast operates on historical batch data. It is not a live traffic telemetry or real-time monitoring system.

## 2. Objectives

- Forecast traffic volume and average speed across 30-, 60-, 90-, and 120-minute horizons.
- Classify congestion into Free-flow, Moderate, Heavy, and Severe.
- Estimate future travel time.
- Investigate accident-risk prediction using historical road-level information.
- Compare classical machine-learning models with GRU deep learning.
- Evaluate prediction uncertainty for regression forecasts.
- Present predictions and historical analysis through an interactive dashboard.
- Support controlled data uploads, training workflows, and report exports.

## 3. System Architecture

```text
Raw Traffic Data
       |
       v
Data Ingestion
       |
       v
Data Cleaning & Validation
       |
       v
Data Integration
       |
       v
Feature Engineering
       |
       v
Chronological Data Splitting
       |
       +----------------------+
       |                      |
       v                      v
Classical ML             Deep Learning
       |                      |
       v                      v
Regression &             GRU Model
Classification                |
       |                      |
       +----------+-----------+
                  |
                  v
             Model Evaluation
                  |
                  v
          Saved Model Artifacts
                  |
                  v
           Streamlit Dashboard
                  |
          +-------+-------+
          |       |       |
          v       v       v
        Upload  Training Reports
                        & Export
```

The repository separates data processing, modelling, dashboard functionality, backend services, and experiment scripts.

## 4. Dataset

The project uses traffic, weather, and calendar information.

| Dataset | Purpose |
|---|---|
| Traffic sensor log | Traffic volume, speed, occupancy and road observations |
| Weather observations | Weather conditions and environmental information |
| Calendar events | Calendar and event-related information |

### Dataset characteristics

- Road segments: 25
- Observation interval: 30 minutes
- Original traffic records: 178,468
- Deduplicated records: 176,701
- Observation period: January–May 2025
- Processed dataset: 176,701 rows and 49 columns

An external Delhi traffic probe dataset was also investigated. It is not part of the final tracked dataset.

## 5. Data Processing and Quality

The processing workflow includes:

1. Loading traffic, weather, and calendar datasets.
2. Checking column names, data types, missing values, and invalid ranges.
3. Identifying duplicate traffic records.
4. Cleaning individual datasets.
5. Merging datasets using road identifiers and timestamps.
6. Generating model-ready features.
7. Producing data-quality reports and correction logs.

### Data-quality audit

| Audit item | Result |
|---|---:|
| Original traffic records | 178,468 |
| Records after deduplication | 176,701 |
| Duplicate records removed | 1,767 |
| Records after validation | 176,701 |
| Cells modified during correction | 704 |

Recorded corrections:

- `traffic_volume`: 239 cells
- `avg_speed`: 236 cells
- `occupancy`: 229 cells

No additional rows were removed during the recorded validation stage.

Quarantine and correction reports were generated to document data-quality issues.

**Audit limitation:** The original validation script was unavailable during the final clean-room audit. Its recorded behaviour was reconstructed and checked against the available outputs. This is not claimed as a fresh execution of the original validation script.

## 6. Feature Engineering

Feature engineering was used to capture temporal and road-level traffic patterns.

Investigated features include:

- Historical lag features.
- Rolling statistical features.
- Time-based features.
- Peak-period information.
- Road-level identifiers.
- Weather-related variables.
- Corridor-level features.
- Interaction features.

## 7. Machine Learning Experiments

FlowCast involved multiple rounds of experiments rather than relying on a single model.

The exploratory scripts and diagnostic work are preserved separately under `src/analysis/experiments/`.

### 7.1 Traffic forecasting and regression

Investigated model families:

- Linear Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.
- XGBoost.
- LightGBM.
- CatBoost.
- Extra Trees.
- HistGradientBoosting.
- GRU neural network.

Regression experiments covered traffic volume, average speed, and travel time across multiple forecast horizons.

### 7.2 GRU experiments

A GRU model was developed to investigate whether sequential traffic patterns could improve forecasting performance.

Experiments included:

- Road-specific sequence preparation.
- Time-aware train, validation, and test separation.
- Preprocessing fitted using training data.
- Target scaling.
- Multiple random seeds.
- Validation-based model selection.
- Comparison against classical regression models.

The selected GRU experiment improved on the reported classical volume baseline, although the difference was modest.

### 7.3 Congestion classification

Congestion classification was investigated across four categories:

- Free-flow.
- Moderate.
- Heavy.
- Severe.

Experiments included:

- Multiple classification model configurations.
- Class-specific specialists.
- Hierarchical classification.
- Probability optimisation.
- Historical traffic features.
- Corridor-level features.
- Multiple random seeds.
- Final CatBoost evaluation.
- Boundary-aware and severe-transition experiments.
- GRU and hybrid approaches.

Corridor-level features produced a modest improvement, but overall performance remained below the original PRD target.

### 7.4 Accident-risk prediction

Accident-risk prediction was one of the most challenging parts of the project.

The target represented whether at least one accident occurred on the same road within the future prediction window.

Experiments investigated:

- Multiple model families.
- Road identity features.
- Historical traffic information.
- Feature interactions.
- Class weighting.
- Alternative target formulations.
- Weather-related features.
- Peak-period features.
- Hyperparameter search.
- Corridor-level features.
- Resampling strategies.
- Threshold analysis.
- External dataset investigation.

Despite extensive experimentation, the model did not achieve the required predictive performance.

## 8. Final Model Results

The following results represent reported final experiments. Results from different experiments and evaluation procedures should not be treated as directly interchangeable.

### 8.1 Traffic volume forecasting

| Forecast horizon | MAPE | PRD target |
|---|---:|---:|
| 30 minutes | 9.20% | ≤12% |
| 60 minutes | 9.33% | ≤12% |
| 90 minutes | 9.43% | ≤12% |
| 120 minutes | 9.59% | ≤12% |

**Result: Met.** The reported volume forecasting results meet the PRD MAPE requirement across all four horizons.

### 8.2 GRU comparison

| Model | Reported RMSE |
|---|---:|
| Classical baseline | 56.829 |
| GRU | 55.456 |
| Supplementary three-seed GRU average | 54.896 |

The selected GRU experiment improved on the reported classical baseline.

### 8.3 Congestion classification

| Experiment | Macro-F1 |
|---|---:|
| Final CatBoost + corridor features, two-seed mean | 0.774 |
| PRD target | 0.800 |

**Result: Not met.** The final reported congestion result is below the PRD target. This target is closed following extensive experimentation.

Previously evaluated advanced congestion models:

| Horizon | Macro-F1 |
|---|---:|
| 30 minutes | 0.766 |
| 60 minutes | 0.761 |
| 90 minutes | 0.764 |
| 120 minutes | 0.762 |

Heavy and Severe congestion remained more difficult classes to distinguish.

### 8.4 Accident-risk classification

| Metric | Final result | PRD target |
|---|---:|---:|
| ROC-AUC | 0.602 | ≥0.750 |
| PR-AUC | 0.019 | — |

**Result: Not met.** The final reported accident-risk model did not meet the PRD success criterion. This target is closed following extensive experimentation.

The positive-event base rate was approximately 0.97%.

### 8.5 Prediction intervals

Regression prediction intervals were integrated using validation-set absolute residuals.

The system provides:

- 90% prediction intervals.
- 95% prediction intervals.
- Target-specific and horizon-specific calibration values.
- Lower and upper prediction bounds in regression prediction outputs.
- Held-out test coverage evaluation.

The intervals use global target/horizon calibration values, rather than road-specific calibration.

Empirical held-out coverage is close to the nominal levels in the reported evaluation. This is an evaluation result, not a guarantee of future coverage.

Congestion probabilities remain uncalibrated, and accident-risk outputs remain experimental ranking scores.

## 9. Why Two Model Targets Were Not Reached

Both targets were pursued through an extensive experiment search across all four horizons: 30, 60, 90, and 120 minutes.

The project team conducted multiple rounds of investigation, experimentation, model comparison, feature engineering, validation and evaluation. These included work on classical machine-learning approaches, deep learning, hybrid methods, imbalance handling, feature combinations, hyperparameter optimisation and threshold analysis.

No approach produced a reliable improvement sufficient to meet both targets while preserving the evaluation protocol.

Further attempts that produced apparent improvements through unsuitable validation or potential information leakage were not accepted as valid final results.

The final reported metrics were retained rather than presenting misleading improvements.

### 9.1 Experiment rules

Experiments followed these rules:

- Chronological splits only. Random splitting and k-fold validation were not used as the final evaluation protocol.
- Preprocessing was fitted on training data only.
- Model selection used validation data or time-blocked cross-validation.
- The test set was reserved for one-shot final evaluation scripts.
- Improvements that compromised evaluation integrity were not accepted.

### 9.2 Accident risk: ROC-AUC target ≥0.75

**Final test ROC-AUC: 0.602**

| Attempt | Result |
|---|---|
| RandomForest, ExtraTrees, XGBoost and LightGBM | First-round validation ROC-AUC 0.48–0.56 across horizons |
| SVM baselines | No gain |
| Road ID, accident history, interactions, weather and peak-hour features | No reliable gain |
| Alternative target definition and external data | No gain |
| Hyperparameter search: 30 configurations, time-blocked CV | Best 0.6122 vs baseline 0.6094; better in 2 of 4 folds |
| Corridor features | −0.0051 in CV; better in 1 of 4 folds |
| Class weighting, oversampling and undersampling | ROC-AUC dropped 0.006–0.017 |
| Corridor and history feature combinations across four horizons | At most +0.002; some configurations performed worse |
| Random versus chronological split check | Chronological 0.569 vs random 0.607 |

The random split result was not accepted as the final result because it can leak temporal information.

**Final accident evaluation**

- Test ROC-AUC: 0.602.
- Test PR-AUC: 0.019.
- Positive-event base rate: 0.0097.
- Positive test observations: 249.
- Test records: 25,798.
- Cross-validated ROC-AUC at 30/60/90/120 minutes: 0.607 / 0.594 / 0.571 / 0.566.
- Shuffled-label chance band: 0.48–0.52.
- Results were stable across seeds 7, 42 and 43, within 0.004.

**Why the target was not reached**

1. **Very few accident events:** Fewer than 1% of windows were positive. Only approximately 1,360 positive observations existed across training and validation.
2. **Limited predictive information:** Speed, volume, weather, time and road conditions provided weak separation between accident and non-accident windows.
3. **Richer features did not solve the problem:** Corridor and history features provided at most approximately +0.002 improvement.
4. **Resampling did not improve ranking:** Class balancing methods reduced ROC-AUC by approximately 0.006–0.017.
5. **Longer horizons were harder:** Cross-validated ROC-AUC declined from 0.607 at 30 minutes to 0.566 at 120 minutes.
6. **Alert reliability was insufficient:** At the frozen threshold, the model detected 78 of 249 accidents but generated 3,399 false alarms. Precision was approximately 0.022.
7. **Recall alone is misleading:** Reaching approximately 70% recall required flagging around 60% of all windows. This does not demonstrate a useful improvement in accident prediction.

### 9.3 Congestion: Macro-F1 target ≥0.80

**Final test Macro-F1: 0.774**

| Attempt | Result |
|---|---|
| Tuned RandomForest and advanced boosting models | Test Macro-F1 0.766 at 30 minutes; approximately 0.76 at other horizons |
| CatBoost with class balancing | Similar to advanced models |
| Class specialists and hierarchical models | No gain |
| Threshold and probability tuning | No gain |
| History features | No gain |
| GRU out-of-fold and meta-model experiments | No gain |
| Boundary-aware and severe-transition experiments | No gain |
| Corridor features | Validation 0.768; test 0.774 vs 0.766 |
| Second corridor-feature round | 0.7680 vs 0.7684; no further gain |
| Seed averaging | +0.0002, below the 0.002 acceptance gate |
| Corridor features across all horizons | CV gains of +0.007, +0.005, +0.002 and 0.000 |

Corridor features produced a small but measurable improvement at the 30-minute horizon.

**Final congestion evaluation**

The reported test Macro-F1 increased from 0.766 to 0.774 after adding corridor features, an improvement of +0.008.

Per-class F1 results:

| Class | F1 |
|---|---:|
| Free-flow | 0.957 |
| Moderate | 0.820 |
| Heavy | 0.640 |
| Severe | 0.636 |

**Why the target was not reached**

1. **Heavy and Severe classes limit Macro-F1:** The weaker F1 scores for these classes reduce the four-class average.
2. **Congestion boundaries are fuzzy:** Labels are derived from thresholds on traffic measurements. Observations close to a boundary can look very similar.
3. **Threshold tuning did not help:** Precision and recall were already relatively balanced.
4. **Corridor information had limited impact:** It helped at shorter horizons, but the improvement diminished as the forecast horizon increased.
5. **Multiple methods reached a similar performance range:** The experiments generally remained between approximately 0.75 and 0.774.

### 9.4 Final conclusion on model performance

The accident-risk and congestion targets were investigated extensively across all four prediction horizons.

The experiments covered multiple model families, feature engineering strategies, class imbalance approaches, hyperparameter searches, threshold analysis, classical and sequence models, and validation strategies.

The final metrics remain:

- Congestion Macro-F1: **0.774 — PRD target not met.**
- Accident-risk ROC-AUC: **0.602 — PRD target not met.**

These are final experimental outcomes, not unfinished model-development tasks.

The project does not claim that the targets were achieved. It documents the results, the approaches investigated, and the reasons that further apparent improvements were not accepted when they could compromise evaluation integrity.

### 9.5 Experiment evidence locations

The experiment reports are stored under the project root:

**Accident-risk evaluation**

- `outputs/accident_risk_final_test_evaluation_01/final_test_report.json`
- `outputs/accident_hyperparameter_search_01/`
- `outputs/accident_all_horizons_01/`

**Congestion evaluation**

- `outputs/congestion_corridor_final_test_01/final_test_report.json`
- `outputs/congestion_corridor_features_experiment_01/`
- `outputs/congestion_corridor_features_experiment_02/`
- `outputs/congestion_all_horizons_01/`

**Combined final evaluation**

- `outputs/final_test_evaluation/final_test_metrics.csv`

Exploratory Python scripts and diagnostics are preserved under `src/analysis/experiments/`.

## 10. Dashboard

FlowCast includes an interactive dashboard developed using Streamlit and Plotly.

The dashboard currently contains **11 navigation options**.

### 10.1 Dashboard navigation

| No. | View | Purpose |
|---:|---|---|
| 1 | Overview | Corridor-level traffic summary and congestion hotspots |
| 2 | Live Prediction | Displays traffic forecast information and prediction intervals |
| 3 | Historical Trends | Explores historical traffic behaviour |
| 4 | Congestion Heatmap | Visualises historical congestion patterns |
| 5 | Road Comparison | Compares traffic conditions across road segments |
| 6 | Model Performance | Presents model evaluation information |
| 7 | Feature Importance | Examines influential model features |
| 8 | Forecast Visualisation | Displays forecasts across prediction horizons |
| 9 | Prediction Confidence | Presents regression interval calibration and empirical coverage |
| 10 | Weather vs Traffic | Explores historical relationships between weather and traffic |
| 11 | Data, Training & Reports | Provides data upload, controlled training and report-export workflows |

### 10.2 Overview

The Overview page presents:

- Number of road segments.
- Latest recorded traffic volume.
- Average speed.
- Congested and severe segment counts.
- Northline Corridor map.
- Congestion hotspots.

The displayed dataset status identifies the historical batch data and its observation period.

### 10.3 Live Prediction

The Live Prediction page displays forecasts for supported regression targets and prediction horizons.

Regression prediction outputs include:

- Predicted value.
- 90% lower and upper interval bounds.
- 95% lower and upper interval bounds.
- Road and forecast metadata.

### 10.4 Prediction Confidence

The Prediction Confidence page presents:

- Validation-residual-based interval calibration.
- Held-out test coverage.
- Target-specific and horizon-specific coverage results.
- Empirical coverage visualisations.

The displayed coverage represents the percentage of held-out test observations that fell inside the corresponding interval.

These are empirical results, not guaranteed future coverage.

### 10.5 Data, Training & Reports

This supporting module contains three tabs.

**1. Data Upload & Quarantine**

- Accepts FlowCast-formatted CSV uploads.
- Provides validation and quarantine handling.
- Documents invalid records.
- Supports quarantine-log downloads.
- Does not overwrite the original processed dataset.

**2. Controlled Model Training**

- Provides a controlled model-training interface.
- Separates training actions from ordinary dashboard use.
- Does not automatically retrain models during ordinary dashboard navigation.
- Requires explicit user interaction for the controlled training workflow.

**3. Export Reports & Insights**

- Discovers saved JSON and CSV evaluation reports.
- Discovers model cards.
- Provides report and analytics selection.
- Supports report downloads.

### 10.6 Dashboard verification

All 11 navigation options were tested using Streamlit AppTest.

**Result: 11/11 pages passed without Streamlit exceptions.**

The dashboard usability walkthrough and three-click navigation requirement were also completed.

## 11. Project Structure

```text
FlowCast/
│
├── backend/
│   ├── main.py
│   ├── model_service.py
│   └── service.py
│
├── dashboard/
│   ├── app.py
│   ├── data_access.py
│   ├── live_prediction.py
│   ├── requirements.txt
│   └── .streamlit/
│
├── data/
│   ├── experiments/
│   ├── external/
│   ├── interim/
│   ├── model_ready/
│   ├── processed/
│   └── quarantine/
│
├── model_cards/
│   ├── accident_risk_xgboost.md
│   ├── congestion_catboost_corridor.md
│   ├── volume_advanced_model.md
│   └── volume_gru_extended.md
│
├── scripts/
│
├── src/
│   ├── analysis/
│   │   ├── experiments/
│   │   ├── accident_all_horizons_01.py
│   │   ├── accident_risk_competition.py
│   │   ├── advanced_models.py
│   │   ├── classical_models.py
│   │   ├── congestion_all_horizons_01.py
│   │   ├── congestion_corridor_final_test_01.py
│   │   ├── final_test_evaluation.py
│   │   ├── final_test_accident_risk.py
│   │   └── ...
│   │
│   └── data/
│       ├── profile_data.py
│       ├── quality_checks.py
│       ├── validate_traffic.py
│       ├── clean_data.py
│       ├── clean_weather.py
│       ├── clean_calendar.py
│       ├── merge_datasets.py
│       └── feature_engineering.py
│
├── tests/
│
├── outputs/
├── run_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

The `src/analysis/experiments/` directory preserves exploratory experiments, diagnostics, investigations, and supporting research scripts.

Final analysis and pipeline scripts remain in their expected locations.

Generated datasets, trained model outputs, local environments, backups, and large experimental artifacts are handled separately from ordinary source-code tracking.

## 12. Installation

### Requirements

- Python 3.10 or later, subject to dependency compatibility.
- pip.
- Git.
- Windows, Linux, or macOS environment.

### Clone the repository

```bash
git clone https://github.com/SIVAFR/FlowCast-Intelligence.git
cd FlowCast-Intelligence
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r dashboard/requirements.txt
```

The automated test suite also requires pytest and the dependencies used by the FastAPI test client.

**Artifact requirement:** The processed dataset and trained model artifacts are required for full dashboard and inference functionality. Large generated artifacts are not necessarily included in the standard Git repository.

## 13. Running the Application

From the project root, activate the virtual environment.

### Start the Streamlit dashboard

```powershell
streamlit run dashboard/app.py
```

### Start the FastAPI backend

In a separate terminal:

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The FastAPI interactive documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The dashboard and backend should be started separately when using functionality that depends on the API service.

**Important:** The dashboard uses historical batch data. Running the application does not create a live traffic-data connection.

## 14. Pipeline Execution

The repository includes a central pipeline runner.

List available stages:

```powershell
python run_pipeline.py --list
```

Preview the execution plan:

```powershell
python run_pipeline.py --dry-run
```

Run selected stages:

```powershell
python run_pipeline.py --stages data,classical
```

Available stages:

| Stage | Purpose |
|---|---|
| data | Data processing and preparation |
| classical | Classical machine-learning workflow |
| sequence | Sequence-model workflow |
| congestion | Congestion classification workflow |
| accident | Accident-risk workflow |

Full pipeline invocation:

```powershell
python run_pipeline.py --allow-overwrite
```

**Warning:** Pipeline execution can overwrite generated data and model outputs. Use a separate working copy when reproducing the pipeline. Preserve final model artifacts and experiment evidence.

## 15. Testing and Verification

FlowCast includes automated backend, service, and dataset-integrity tests.

### 15.1 Automated tests

Run from the project root:

```powershell
python -m pytest -q
```

### 15.2 Latest automated test results

| Test suite | Tests passed |
|---|---:|
| API tests | 40 |
| Dataset integrity tests | 24 |
| Backend service tests | 14 |
| **Total** | **78** |

**Latest clean-room result: 78 passed, 0 failed.**

A non-blocking Starlette deprecation warning was reported concerning the use of `httpx` with its test client.

### 15.3 Pipeline verification

A clean-room verification was performed in `FlowCast_CleanRoom2`.

- All 32 pipeline scripts were recognised.
- Pipeline dry run completed successfully.
- All 11 data-stage scripts completed successfully.
- The processed dataset was rebuilt with 176,701 rows and 49 columns.
- All four prediction horizons were prepared.
- The automated test suite passed with 78 tests.

The data-stage reproduction and automated test results were verified in the clean-room environment.

### 15.4 Dashboard verification

The Streamlit AppTest smoke test checked all 11 navigation options.

**Result: 11/11 pages passed.**

The dashboard usability walkthrough and three-click navigation requirement were completed.

### 15.5 Model artifact verification

The final local artifact inventory identified 20 expected model artifacts:

- 12 regression artifacts.
- 4 congestion artifacts.
- 4 accident-risk artifacts.

All 20 were found.

### 15.6 Real model inference verification

Direct inference checks were performed using the available latest road snapshot.

- 12 regression model combinations executed successfully.
- 4 congestion model combinations executed successfully.
- 4 accident-risk model combinations executed successfully.

**Result: 20/20 model inference checks succeeded.**

Successful inference execution confirms that the saved artifacts can be loaded and used in the tested environment. It does not independently establish predictive accuracy.

### 15.7 Batch inference performance benchmark

The PRD requires full-corridor batch inference within 30 seconds per forecast horizon.

A benchmark was performed using the backend prediction services and the latest available road snapshot.

The benchmark covered:

- 24 road records per prediction service.
- Five prediction services: traffic volume, average speed, travel time, congestion, and accident risk.
- Four horizons: 30, 60, 90, and 120 minutes.
- Cold execution, including model loading.
- Warm execution after model loading.

| Horizon | Cold execution | Warm execution |
|---|---:|---:|
| 30 minutes | 6.65 s | 0.13 s |
| 60 minutes | 6.78 s | 0.29 s |
| 90 minutes | 0.25 s | 0.13 s |
| 120 minutes | 4.36 s | 0.20 s |

**Result: Met.** All measured horizon executions were below the PRD's 30-second requirement, including cold execution.

Benchmark scope: 24 latest-snapshot road records per service and horizon. Hardware specifications were not separately recorded. This is not a benchmark over the entire historical dataset.

### 15.8 Reproducibility and engineering verification

The following project checks were completed:

- Clean-room data-pipeline reproduction.
- Automated test execution.
- Pipeline dry-run verification.
- Model artifact availability checks.
- Real model inference checks.
- Batch inference performance benchmark.
- Dashboard usability walkthrough.
- Three-click navigation verification.
- Data and model lineage verification.
- Cross-platform execution verification.
- Final project documentation and acceptance review.

The clean-room data reproduction did not involve freshly retraining every historical model or independently reproducing every previously reported model metric. The frozen final model artifacts were preserved.

## 16. PRD Traceability

The PRD requirements were reviewed against the implemented system and recorded verification evidence.

| Requirement | Description | Final status |
|---|---|---|
| FR-01 | Data ingestion | Completed |
| FR-02 | Schema, type, range validation and rejected-record logging | Implemented and verified |
| FR-03 | Missing values, duplicates and outlier handling | Implemented and audited |
| FR-04 | Traffic, weather and calendar integration | Completed |
| FR-05 | Feature engineering | Completed |
| FR-06 | Analysis-ready dataset and quality reporting | Completed |
| FR-07 | Classical regression models | Implemented and evaluated |
| FR-08 | Congestion and accident classification, including SVM baseline | Implemented and evaluated |
| FR-09 | GRU/LSTM from scratch | GRU implemented and evaluated |
| FR-10 | Predictions across road segments and forecast windows | Completed |
| FR-11 | Confidence and uncertainty estimation | Regression prediction intervals implemented and evaluated |
| FR-12 | Model persistence and reload | Completed |
| FR-13 | Interactive near-term prediction | Completed |
| FR-14 | Historical trends, heatmaps and road comparison | Completed |
| FR-15 | Metrics, feature importance and forecast visualisations | Completed |
| FR-16 | Weather versus traffic analysis | Completed |
| FR-17 | Upload new data and trigger predictions | Implemented and verified |
| FR-18 | Export selected-period reports | Implemented and verified |

### Model performance requirements

| Requirement | Target | Final result | Status |
|---|---:|---:|---|
| Traffic-volume MAPE | ≤12% | 9.20–9.59% | Met |
| Congestion Macro-F1 | ≥0.80 | 0.774 | Not met after extensive experiments |
| Accident-risk ROC-AUC | ≥0.75 | 0.602 | Not met after extensive experiments |

### Non-functional requirements

| Requirement | Verification evidence | Status |
|---|---|---|
| Batch inference within 30 seconds per horizon | Cold and warm benchmark completed | Met |
| At least 150,000 records | 176,701 processed records | Met |
| Deterministic seeded experiments | Seeded experiments and chronological evaluation documented | Completed |
| Modular and maintainable implementation | Modular project structure and documentation | Completed |
| Dashboard navigation within three clicks | Usability walkthrough completed | Met |
| No silent data loss | Validation, correction and quarantine reporting | Verified |
| Cross-platform execution | Execution verification completed | Completed |
| Full input and model lineage | Data and model lineage verification completed | Completed |

### Acceptance summary

The implementation, data processing, dashboard, inference workflows, performance verification, reproducibility checks, documentation and engineering acceptance work were completed and reviewed.

The two classification performance targets remain unmet despite extensive experimentation. They are documented as final technical limitations rather than unfinished development tasks.

## 17. Known Limitations

1. **Accident prediction:** Final reported ROC-AUC is 0.602, below the PRD target of 0.75. Severe class imbalance and weak predictive signal remain major challenges.

2. **Congestion classification:** Final reported Macro-F1 is 0.774, below the target of 0.80. Heavy and Severe congestion remain difficult classes.

3. **Accident alert reliability:** The accident-risk model produces too many false positives to be considered a reliable operational alert system.

4. **Prediction uncertainty:** Regression intervals are available and evaluated empirically, but future coverage is not guaranteed. Congestion probabilities remain uncalibrated.

5. **External generalisation:** Experiments are based primarily on the available Northline Corridor dataset. Performance on other road networks has not been established.

6. **Historical batch operation:** The project does not provide a live traffic telemetry connection or closed-loop traffic control.

7. **Model performance limits:** Further apparent gains that compromise chronological evaluation or introduce leakage are not accepted as valid improvements. The final classification results are retained transparently.

## 18. Reproducibility and Safety

The repository intentionally excludes or separately manages:

- Virtual environments.
- Generated model outputs.
- Large model binaries.
- Intermediate and processed datasets.
- Local backups and archives.
- Environment secrets.
- Temporary training files.

Original data files and source scripts should be checked for licensing and redistribution permissions before public release.

Do not commit API keys, passwords, tokens, or other private configuration values.

For final reproduction, use a separate working copy and preserve the original experiment outputs.

---

## Model Cards

Individual model documentation is maintained in `model_cards/`:

- `accident_risk_xgboost.md`
- `congestion_catboost_corridor.md`
- `volume_advanced_model.md`
- `volume_gru_extended.md`

These documents describe the selected models, their evaluation, and relevant limitations.

---

## Conclusion

FlowCast demonstrates an end-to-end research and engineering workflow for traffic-data processing, feature engineering, classical machine learning, deep-learning forecasting, prediction-interval evaluation, and interactive traffic analytics.

The project achieved its traffic-volume MAPE objective across all four forecast horizons and demonstrated improvement from the reported GRU experiment over the classical baseline.

Regression prediction intervals were integrated and evaluated on a separate held-out test split.

The dashboard contains 11 navigation options, including nine analytical views, an Overview page, and a supporting module for data upload, controlled training, and report export.

The project also completed its data-pipeline reproduction, automated testing, inference performance benchmark, dashboard verification, lineage review, and engineering acceptance work.

Congestion classification and accident-risk prediction did not reach their original PRD targets despite extensive experimentation. These outcomes are documented transparently as final technical findings. No misleading performance improvements or leakage-based results are presented as successful outcomes.

**FlowCast is a completed research and demonstration project, not a certified road-safety or emergency-response prediction service.**

