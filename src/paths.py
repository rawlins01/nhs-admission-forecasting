from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
NOTES_DIR = REPORTS_DIR / "chapter4_notes"

MODELS_DIR = PROJECT_ROOT / "models"
NAIVE_DIR = MODELS_DIR / "naive"
SES_DIR = MODELS_DIR / "ses"
ARIMA_DIR = MODELS_DIR / "arima"
RF_DIR = MODELS_DIR / "random_forest"


def ensure_directories() -> None:
    for path in [
        INTERIM_DIR,
        PROCESSED_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        NOTES_DIR,
        NAIVE_DIR,
        SES_DIR,
        ARIMA_DIR,
        RF_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)