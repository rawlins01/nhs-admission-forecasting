from __future__ import annotations

import pandas as pd

from src.models.naive_model import predict_naive
from src.models.ses_model import predict_ses
from src.models.arima_model import predict_arima
from src.models.random_forest_model import predict_random_forest


def run_all_models(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[pd.DataFrame]:
    return [
        predict_naive(train_df, test_df),
        predict_ses(train_df, test_df),
        predict_arima(train_df, test_df),
        predict_random_forest(train_df, test_df),
    ]