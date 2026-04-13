from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: pd.Series, y_pred: pd.Series) -> float:
    y_true = pd.to_numeric(y_true, errors="coerce")
    y_pred = pd.to_numeric(y_pred, errors="coerce")
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    value = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return float(value)


def build_metrics_table(predictions_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for model_name, grp in predictions_df.groupby("model"):
        y_true = grp["emergency_admissions_total"].astype(float)
        y_pred = grp["prediction"].astype(float)

        rows.append(
            {
                "model": model_name,
                "MAE": mae(y_true, y_pred),
                "RMSE": rmse(y_true, y_pred),
                "MAPE": mape(y_true, y_pred),
            }
        )

    result = pd.DataFrame(rows)
    result["rank_rmse"] = result["RMSE"].rank(method="dense", ascending=True).astype(int)
    result["rank_mae"] = result["MAE"].rank(method="dense", ascending=True).astype(int)
    result = result.sort_values(["rank_rmse", "rank_mae", "model"]).reset_index(drop=True)
    return result


def build_provider_error_table(predictions_df: pd.DataFrame) -> pd.DataFrame:
    df = predictions_df.copy()
    df["absolute_error"] = (df["emergency_admissions_total"] - df["prediction"]).abs()
    df["squared_error"] = (df["emergency_admissions_total"] - df["prediction"]) ** 2
    return df.sort_values(["model", "provider_code"]).reset_index(drop=True)


def build_wide_predictions_table(predictions_df: pd.DataFrame) -> pd.DataFrame:
    base = (
        predictions_df[["provider_code", "provider_name", "month", "emergency_admissions_total"]]
        .drop_duplicates()
        .rename(columns={"emergency_admissions_total": "actual_emergency_admissions"})
        .sort_values(["provider_code", "month"])
        .reset_index(drop=True)
    )

    pred_wide = predictions_df.pivot_table(
        index=["provider_code", "provider_name", "month"],
        columns="model",
        values="prediction",
        aggfunc="first",
    ).reset_index()

    pred_wide.columns.name = None

    result = base.merge(
        pred_wide,
        on=["provider_code", "provider_name", "month"],
        how="left",
    )

    model_columns = [
        c for c in result.columns
        if c not in ["provider_code", "provider_name", "month", "actual_emergency_admissions"]
    ]

    for col in model_columns:
        clean_name = (
            col.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(",", "")
        )
        result[f"abs_error_{clean_name}"] = (
            result["actual_emergency_admissions"] - result[col]
        ).abs()

    return result.sort_values(["provider_code", "month"]).reset_index(drop=True)