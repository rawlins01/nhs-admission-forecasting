from __future__ import annotations

from src.paths import (
    ensure_directories,
    INTERIM_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    NOTES_DIR,
)
from src.data.load_data import load_all_raw_csvs
from src.data.preprocess import preprocess_combined_raw
from src.data.build_features import build_model_features, make_train_test_split
from src.models.train_all import run_all_models
from src.evaluation.evaluate import evaluate_all_predictions
from src.evaluation.summary import write_model_summary
from src.visualization.plots import (
    plot_monthly_totals,
    plot_model_comparison,
    plot_actual_vs_predicted,
)
from src.visualization.tables import (
    save_descriptive_statistics,
    save_missing_values_summary,
)


def main() -> None:
    ensure_directories()

    # Step 1: Load raw data
    raw_df = load_all_raw_csvs()
    raw_df.to_csv(INTERIM_DIR / "combined_provider_month.csv", index=False)

    # Step 2: Clean and aggregate
    cleaned_df = preprocess_combined_raw(raw_df)
    cleaned_df.to_csv(INTERIM_DIR / "cleaned_provider_month.csv", index=False)

    # Step 3: Feature engineering
    features_df = build_model_features(cleaned_df)
    features_df.to_csv(PROCESSED_DIR / "modeling_dataset.csv", index=False)

    # Step 4: Train/test split
    train_df, test_df = make_train_test_split(features_df)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # Step 5: Descriptive tables
    save_descriptive_statistics(cleaned_df, TABLES_DIR / "descriptive_statistics.csv")
    save_missing_values_summary(features_df, TABLES_DIR / "missing_values_summary.csv")

    # Step 6: Descriptive figures
    plot_monthly_totals(
        cleaned_df,
        value_col="attendance_total",
        title="Monthly Total Attendance (Jan-Apr 2023)",
        filepath=FIGURES_DIR / "attendance_trend.png",
    )
    plot_monthly_totals(
        cleaned_df,
        value_col="emergency_admissions_total",
        title="Monthly Total Emergency Admissions (Jan-Apr 2023)",
        filepath=FIGURES_DIR / "admissions_trend.png",
    )

    # Step 7: Run all models
    prediction_frames = run_all_models(train_df, test_df)

    # Step 8: Evaluate
    predictions_df, metrics_df, provider_error_df, wide_predictions_df = evaluate_all_predictions(prediction_frames)

    predictions_df.to_csv(TABLES_DIR / "forecast_outputs_long.csv", index=False)
    metrics_df.to_csv(TABLES_DIR / "model_metrics.csv", index=False)
    provider_error_df.to_csv(TABLES_DIR / "provider_level_errors_long.csv", index=False)
    wide_predictions_df.to_csv(TABLES_DIR / "provider_level_predictions_wide.csv", index=False)

    # Step 9: Write summary
    write_model_summary(metrics_df, NOTES_DIR / "model_performance_summary.txt")

    # Step 10: Evaluation figures
    plot_model_comparison(metrics_df, FIGURES_DIR / "model_comparison_bar_chart.png")

    model_plot_map = {
        "Naive Forecast": "actual_vs_predicted_naive.png",
        "Holt-Winters Exponential Smoothing": "actual_vs_predicted_ses.png",
        "ARIMA(1,1,1)": "actual_vs_predicted_arima.png",
        "Random Forest Regression": "actual_vs_predicted_rf.png",
    }

    for model_name, filename in model_plot_map.items():
        plot_actual_vs_predicted(
            predictions_df,
            model_name=model_name,
            filepath=FIGURES_DIR / filename,
        )

    print("Pipeline completed successfully.")
    print(f"Cleaned data saved to: {INTERIM_DIR / 'cleaned_provider_month.csv'}")
    print(f"Modeling data saved to: {PROCESSED_DIR / 'modeling_dataset.csv'}")
    print(f"Metrics saved to: {TABLES_DIR / 'model_metrics.csv'}")
    print(f"Wide predictions saved to: {TABLES_DIR / 'provider_level_predictions_wide.csv'}")
    print(f"Provider errors saved to: {TABLES_DIR / 'provider_level_errors_long.csv'}")
    print(f"Summary saved to: {NOTES_DIR / 'model_performance_summary.txt'}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()