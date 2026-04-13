from __future__ import annotations

import pandas as pd

from src.data.validate_data import validate_required_structure


def preprocess_combined_raw(df: pd.DataFrame) -> pd.DataFrame:
    info = validate_required_structure(df)

    provider_id_col = info["provider_id_col"]
    provider_name_col = info["provider_name_col"]
    attendance_cols = info["attendance_cols"]
    emergency_cols = info["emergency_cols"]

    working = df.copy()

    numeric_cols = attendance_cols + emergency_cols
    for col in numeric_cols:
        working[col] = pd.to_numeric(working[col], errors="coerce").fillna(0)

    working["attendance_total"] = working[attendance_cols].sum(axis=1)
    working["emergency_admissions_total"] = working[emergency_cols].sum(axis=1)

    keep_cols = [
        provider_id_col,
        provider_name_col,
        "month",
        "source_file",
        "attendance_total",
        "emergency_admissions_total",
    ]

    cleaned = working[keep_cols].copy()
    cleaned = cleaned.rename(
        columns={
            provider_id_col: "provider_code",
            provider_name_col: "provider_name",
        }
    )

    cleaned["provider_code"] = cleaned["provider_code"].astype(str).str.strip()
    cleaned["provider_name"] = cleaned["provider_name"].astype(str).str.strip()
    cleaned["month"] = pd.to_datetime(cleaned["month"])
    cleaned = cleaned.sort_values(["provider_code", "month"]).reset_index(drop=True)

    return cleaned