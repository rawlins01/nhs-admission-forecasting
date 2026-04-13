from __future__ import annotations

import re
import pandas as pd

from src.config import (
    ATTENDANCE_PATTERNS,
    EMERGENCY_ADMISSION_PATTERNS,
    POSSIBLE_PROVIDER_ID_COLUMNS,
    POSSIBLE_PROVIDER_NAME_COLUMNS,
)


def normalize_column_name(name: str) -> str:
    text = name.strip().lower()

    # Important: handle A&E before replacing &
    text = text.replace("a&e", "ae")
    text = text.replace("&", "and")

    text = text.replace("-", " ")
    text = text.replace("/", " ")
    text = text.replace("hrs", "hours")
    text = text.replace("hr", "hour")

    text = re.sub(r"\bover\s+4\s*hours\b", "over 4 hours", text)
    text = re.sub(r"\bover\s+4\s*hrs\b", "over 4 hours", text)
    text = re.sub(r"\b4\s*\+\s*hours?\b", "4 hours", text)
    text = re.sub(r"\b12\s*\+\s*hours?\b", "12 hours", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def match_columns_by_patterns(df: pd.DataFrame, patterns: list[str]) -> list[str]:
    normalized_to_original = {
        normalize_column_name(col): col for col in df.columns
    }

    matched = []
    missing = []

    for pattern in patterns:
        if pattern in normalized_to_original:
            matched.append(normalized_to_original[pattern])
        else:
            missing.append(pattern)

    if missing:
        available = sorted(normalized_to_original.keys())
        raise ValueError(
            "Missing expected normalized columns:\n"
            f"{missing}\n\n"
            "Available normalized columns are:\n"
            f"{available}"
        )

    return matched


def validate_required_structure(df: pd.DataFrame) -> dict[str, object]:
    provider_id_col = find_first_existing_column(df, POSSIBLE_PROVIDER_ID_COLUMNS)
    provider_name_col = find_first_existing_column(df, POSSIBLE_PROVIDER_NAME_COLUMNS)

    if provider_id_col is None:
        raise ValueError(
            f"Could not find provider ID column from: {POSSIBLE_PROVIDER_ID_COLUMNS}"
        )

    if provider_name_col is None:
        raise ValueError(
            f"Could not find provider name column from: {POSSIBLE_PROVIDER_NAME_COLUMNS}"
        )

    if "month" not in df.columns:
        raise ValueError("Missing 'month' column")

    attendance_cols = match_columns_by_patterns(df, ATTENDANCE_PATTERNS)
    emergency_cols = match_columns_by_patterns(df, EMERGENCY_ADMISSION_PATTERNS)

    return {
        "provider_id_col": provider_id_col,
        "provider_name_col": provider_name_col,
        "attendance_cols": attendance_cols,
        "emergency_cols": emergency_cols,
    }