from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


FEATURE_COLUMNS = [
    "attendance_lag_1",
    "emergency_lag_1",
    "attendance_lag_2",
    "emergency_lag_2",
    "month_num",
    "quarter",
]


def predict_random_forest(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    train_ml = train_df.dropna(subset=FEATURE_COLUMNS + ["emergency_admissions_total"]).copy()

    if train_ml.empty:
        result = test_df[["provider_code", "provider_name", "month", "emergency_admissions_total"]].copy()
        result["prediction"] = 0.0
        result["model"] = "Random Forest Regression"
        return result

    X_train = train_ml[FEATURE_COLUMNS]
    y_train = train_ml["emergency_admissions_total"]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(X_train, y_train)

    rows = []

    for provider_code, provider_test in test_df.groupby("provider_code"):
        provider_test = provider_test.sort_values("month")

        provider_train = train_df[train_df["provider_code"] == provider_code].sort_values("month")
        if provider_train.empty:
            continue

        # Start recursion from last available training values
        last_att_1 = provider_train["attendance_total"].iloc[-1]
        last_emg_1 = provider_train["emergency_admissions_total"].iloc[-1]

        if len(provider_train) >= 2:
            last_att_2 = provider_train["attendance_total"].iloc[-2]
            last_emg_2 = provider_train["emergency_admissions_total"].iloc[-2]
        else:
            last_att_2 = last_att_1
            last_emg_2 = last_emg_1

        for _, actual_row in provider_test.iterrows():
            feature_row = pd.DataFrame(
                [
                    {
                        "attendance_lag_1": float(last_att_1),
                        "emergency_lag_1": float(last_emg_1),
                        "attendance_lag_2": float(last_att_2),
                        "emergency_lag_2": float(last_emg_2),
                        "month_num": int(actual_row["month_num"]),
                        "quarter": int(actual_row["quarter"]),
                    }
                ]
            )

            pred = float(model.predict(feature_row)[0])

            rows.append(
                {
                    "provider_code": actual_row["provider_code"],
                    "provider_name": actual_row["provider_name"],
                    "month": actual_row["month"],
                    "emergency_admissions_total": float(actual_row["emergency_admissions_total"]),
                    "prediction": pred,
                    "model": "Random Forest Regression",
                }
            )

            # Recursive update:
            # attendance for the next step uses the actual observed attendance_total from the dataset
            # because attendance is already present in the test frame as an operational variable.
            last_att_2 = last_att_1
            last_emg_2 = last_emg_1

            last_att_1 = float(actual_row["attendance_total"])
            last_emg_1 = pred

    return pd.DataFrame(rows)