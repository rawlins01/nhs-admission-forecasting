from __future__ import annotations

import warnings
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def predict_ses(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for provider_code, grp in train_df.groupby("provider_code"):
        grp = grp.sort_values("month")
        series = grp["emergency_admissions_total"].astype(float)

        provider_test = test_df[test_df["provider_code"] == provider_code].sort_values("month")
        if provider_test.empty:
            continue

        horizon = len(provider_test)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal=None,
                    damped_trend=True,
                    initialization_method="estimated",
                ).fit()
                preds = fit.forecast(horizon).tolist()
        except Exception:
            preds = [float(series.iloc[-1])] * horizon

        for (_, actual_row), pred in zip(provider_test.iterrows(), preds):
            rows.append(
                {
                    "provider_code": actual_row["provider_code"],
                    "provider_name": actual_row["provider_name"],
                    "month": actual_row["month"],
                    "emergency_admissions_total": float(actual_row["emergency_admissions_total"]),
                    "prediction": float(pred),
                    "model": "Holt-Winters Exponential Smoothing",
                }
            )

    return pd.DataFrame(rows)