from __future__ import annotations

import numpy as np
import pandas as pd


def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working = working.sort_values(["provider_code", "month"]).reset_index(drop=True)

    working["month_num"] = working["month"].dt.month
    working["quarter"] = working["month"].dt.quarter

    working["attendance_lag_1"] = working.groupby("provider_code")["attendance_total"].shift(1)
    working["emergency_lag_1"] = working.groupby("provider_code")["emergency_admissions_total"].shift(1)

    working["attendance_lag_2"] = working.groupby("provider_code")["attendance_total"].shift(2)
    working["emergency_lag_2"] = working.groupby("provider_code")["emergency_admissions_total"].shift(2)

    denominator = pd.to_numeric(working["attendance_total"], errors="coerce")
    numerator = pd.to_numeric(working["emergency_admissions_total"], errors="coerce")

    ratio = np.where(denominator != 0, numerator / denominator, 0.0)
    working["admission_attendance_ratio"] = pd.Series(ratio, index=working.index, dtype="float64")

    return working


def make_train_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["month"] <= pd.Timestamp("2023-09-01")].copy()
    test = df[df["month"] >= pd.Timestamp("2023-10-01")].copy()
    return train, test