# NHS Forecasting Dissertation

This repository contains a small end-to-end forecasting pipeline for NHS provider-level emergency admissions. It combines monthly raw CSV extracts, prepares a provider-month dataset, engineers forecasting features, trains several baseline and benchmark models, evaluates their performance, and exports tables, figures, and summary notes for dissertation reporting.

## Project Scope

The current pipeline is built around four monthly source files:

- January 2023
- February 2023
- March 2023
- April 2023

The workflow aggregates attendances and emergency admissions at provider-month level, uses January to March 2023 as training data, and evaluates one-step-ahead forecasts on April 2023.

## Models Included

The project compares four forecasting approaches for `emergency_admissions_total`:

- Naive forecast
- Simple Exponential Smoothing
- ARIMA(1,0,0)
- Random Forest Regression

## Repository Structure

```text
.
├── data/
│   ├── raw/           # Original monthly CSV files
│   ├── interim/       # Combined and cleaned provider-month datasets
│   └── processed/     # Modeling dataset plus train/test split
├── notebooks/         # Exploratory analysis and experiment notebooks
├── reports/
│   ├── figures/       # Saved charts
│   ├── tables/        # Exported metrics and forecast tables
│   └── chapter4_notes/# Narrative summary files for dissertation writing
├── src/
│   ├── data/          # Loading, validation, preprocessing, feature engineering
│   ├── models/        # Forecasting model implementations
│   ├── evaluation/    # Metrics, summaries, prediction comparison
│   └── visualization/ # Tables and plots
├── tests/             # Placeholder test suite
├── main.py            # End-to-end pipeline entry point
├── requirements.txt
└── pyproject.toml
```

## Data Expectations

Raw files are expected in `data/raw/` with the filenames currently configured in `src/config.py`:

- `January-2023-revised-110523-jjj10a.csv`
- `February-2023-revised-110523-kkk11b.csv`
- `March-2023-revised-110523-lll12c.csv`
- `April-2023-revised-130624-defv1.csv`

The preprocessing layer looks for provider identifiers and names using common NHS-style column names such as:

- `Organisation Code`, `Org Code`, or `Code`
- `Organisation Name`, `Org Name`, `Org name`, or `Name`

Attendance and emergency admission columns are detected using patterns defined in `src/config.py`.

## Setup

This project uses Python 3.10+ and standard scientific Python packages.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Pipeline

Run the complete workflow from the repository root:

```bash
python main.py
```

The pipeline performs the following steps:

1. Load all configured raw CSV files.
2. Validate the required input structure.
3. Clean and aggregate the data to provider-month totals.
4. Build modeling features, including lag variables and an admissions-to-attendance ratio.
5. Split the dataset into training data before April 2023 and a test set for April 2023.
6. Train and generate predictions from all four models.
7. Evaluate predictions using MAE, RMSE, and MAPE.
8. Export tables, figures, and a short written summary.

## Generated Outputs

After a successful run, the main outputs are written to the following locations:

### Data

- `data/interim/combined_provider_month.csv`
- `data/interim/cleaned_provider_month.csv`
- `data/processed/modeling_dataset.csv`
- `data/processed/train.csv`
- `data/processed/test.csv`

### Tables

- `reports/tables/descriptive_statistics.csv`
- `reports/tables/missing_values_summary.csv`
- `reports/tables/forecast_outputs_long.csv`
- `reports/tables/model_metrics.csv`
- `reports/tables/provider_level_errors_long.csv`
- `reports/tables/provider_level_predictions_wide.csv`

### Figures

- `reports/figures/attendance_trend.png`
- `reports/figures/admissions_trend.png`
- `reports/figures/model_comparison_bar_chart.png`
- `reports/figures/actual_vs_predicted_naive.png`
- `reports/figures/actual_vs_predicted_ses.png`
- `reports/figures/actual_vs_predicted_arima.png`
- `reports/figures/actual_vs_predicted_rf.png`

### Notes

- `reports/chapter4_notes/model_performance_summary.txt`

## Notebooks

The `notebooks/` directory contains supporting exploratory and reporting work:

- `01_data_inspection.ipynb`
- `02_preprocessing_and_feature_engineering.ipynb`
- `03_model_experiments.ipynb`
- `04_results_visualisation.ipynb`

These notebooks are useful for dissertation narrative development and method inspection, while `main.py` is the reproducible scripted pipeline.

## Testing

The repository contains a `tests/` directory, but the current test files are placeholders and do not yet provide executable coverage. At this stage, validation is mainly driven by the pipeline outputs and module-level data checks.

## Notes and Limitations

- The forecasting window is currently limited to a single held-out month: April 2023.
- The pipeline assumes the configured raw filenames are present in `data/raw/`.
- Model performance is sensitive to the short training history, especially for provider-level time series models.
- The Random Forest model uses engineered tabular features rather than a sequence-based forecasting framework.

## Dissertation Use

This repository is structured to support a dissertation workflow:

- reproducible data preparation
- transparent comparison of classical and machine-learning models
- exportable charts and tables for write-up
- concise text summaries for interpretation

If the data scope or forecast horizon changes, update `src/config.py`, the train/test split logic in `src/data/build_features.py`, and any reporting assumptions in the notebooks and dissertation notes.
