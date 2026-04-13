from __future__ import annotations

import pandas as pd
from pathlib import Path


def save_descriptive_statistics(df: pd.DataFrame, filepath: Path) -> None:
    desc = df[["attendance_total", "emergency_admissions_total"]].describe().transpose()
    desc.to_csv(filepath, index=True)


def save_missing_values_summary(df: pd.DataFrame, filepath: Path) -> None:
    missing = df.isna().sum().reset_index()
    missing.columns = ["column", "missing_count"]
    missing.to_csv(filepath, index=False)