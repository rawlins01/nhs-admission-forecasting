from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def plot_monthly_totals(df: pd.DataFrame, value_col: str, title: str, filepath: Path) -> None:
    monthly = df.groupby("month", as_index=False)[value_col].sum()

    plt.figure(figsize=(8, 5))
    plt.plot(monthly["month"], monthly[value_col], marker="o")
    plt.title(title)
    plt.xlabel("Month")
    plt.ylabel(value_col.replace("_", " ").title())
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def plot_model_comparison(metrics_df: pd.DataFrame, filepath: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(metrics_df["model"], metrics_df["RMSE"])
    plt.title("Model Comparison by RMSE")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def plot_actual_vs_predicted(preds_df: pd.DataFrame, model_name: str, filepath: Path) -> None:
    grp = preds_df[preds_df["model"] == model_name].copy()
    grp = grp.sort_values("emergency_admissions_total")

    plt.figure(figsize=(8, 5))
    plt.plot(grp["emergency_admissions_total"].to_numpy(), label="Actual", marker="o")
    plt.plot(grp["prediction"].to_numpy(), label="Predicted", marker="x")
    plt.title(f"Actual vs Predicted: {model_name}")
    plt.xlabel("Provider index")
    plt.ylabel("Emergency admissions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()