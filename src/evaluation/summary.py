from __future__ import annotations

from pathlib import Path
import pandas as pd


def write_model_summary(metrics_df: pd.DataFrame, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)

    best_rmse_row = metrics_df.sort_values("RMSE").iloc[0]
    best_mae_row = metrics_df.sort_values("MAE").iloc[0]
    worst_rmse_row = metrics_df.sort_values("RMSE", ascending=False).iloc[0]

    lines = [
        "Model Performance Summary",
        "=========================",
        "",
        f"Best model by RMSE: {best_rmse_row['model']} "
        f"(RMSE={best_rmse_row['RMSE']:.3f}, MAE={best_rmse_row['MAE']:.3f}, MAPE={best_rmse_row['MAPE']:.3f})",
        f"Best model by MAE: {best_mae_row['model']} "
        f"(RMSE={best_mae_row['RMSE']:.3f}, MAE={best_mae_row['MAE']:.3f}, MAPE={best_mae_row['MAPE']:.3f})",
        f"Worst model by RMSE: {worst_rmse_row['model']} "
        f"(RMSE={worst_rmse_row['RMSE']:.3f}, MAE={worst_rmse_row['MAE']:.3f}, MAPE={worst_rmse_row['MAPE']:.3f})",
        "",
        "Interpretation Notes",
        "--------------------",
        "Lower MAE and RMSE indicate better forecasting performance.",
        "RMSE penalizes larger forecast errors more strongly than MAE.",
        "If a simple statistical model outperforms a machine-learning model, this suggests that the available data may favour parsimonious time-series methods.",
    ]

    with filepath.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))