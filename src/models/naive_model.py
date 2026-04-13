from __future__ import annotations

import pandas as pd


def predict_naive(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for provider_code, grp in train_df.groupby("provider_code"):
        grp = grp.sort_values("month")
        last_value = float(grp["emergency_admissions_total"].iloc[-1])

        provider_test = test_df[test_df["provider_code"] == provider_code].sort_values("month")
        if provider_test.empty:
            continue

        for _, row in provider_test.iterrows():
            rows.append(
                {
                    "provider_code": row["provider_code"],
                    "provider_name": row["provider_name"],
                    "month": row["month"],
                    "emergency_admissions_total": float(row["emergency_admissions_total"]),
                    "prediction": last_value,
                    "model": "Naive Forecast",
                }
            )

    return pd.DataFrame(rows)