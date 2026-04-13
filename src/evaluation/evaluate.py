from __future__ import annotations

import pandas as pd

from src.evaluation.metrics import (
    build_metrics_table,
    build_provider_error_table,
    build_wide_predictions_table,
)


def evaluate_all_predictions(
    prediction_frames: list[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    combined_predictions = pd.concat(prediction_frames, ignore_index=True)

    # admissions cannot be negative
    combined_predictions["prediction"] = (
        pd.to_numeric(combined_predictions["prediction"], errors="coerce")
        .clip(lower=0)
    )

    metrics_df = build_metrics_table(combined_predictions)
    provider_error_df = build_provider_error_table(combined_predictions)
    wide_predictions_df = build_wide_predictions_table(combined_predictions)

    return combined_predictions, metrics_df, provider_error_df, wide_predictions_df