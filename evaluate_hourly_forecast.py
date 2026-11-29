from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = PROJECT_ROOT / "outputs" / "hourly_store_sales_test.csv"
METRICS_PATH = PROJECT_ROOT / "outputs" / "phase5_evaluation_metrics.csv"
FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "forecast_intervals.png"
PREDICTION_COLUMNS = {"Naive baseline": "naive_pred", "XGBoost": "xgb_pred"}


def evaluate_predictions(test_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate MAE, RMSE, and MAPE for each model in the test data."""
    required_columns = {"total_qty", *PREDICTION_COLUMNS.values()}
    missing_columns = required_columns.difference(test_df.columns)
    if missing_columns:
        raise ValueError(
            f"Test data is missing required columns: {', '.join(sorted(missing_columns))}"
        )
    if test_df.empty:
        raise ValueError("Test data is empty; evaluation metrics cannot be calculated.")

    actual = pd.to_numeric(test_df["total_qty"], errors="coerce")
    if actual.isna().any() or not np.isfinite(actual.to_numpy()).all():
        raise ValueError("Test data contains invalid actual quantities.")

    results = []
    for model_name, prediction_column in PREDICTION_COLUMNS.items():
        predicted = pd.to_numeric(test_df[prediction_column], errors="coerce")
        if predicted.isna().any() or not np.isfinite(predicted.to_numpy()).all():
            raise ValueError(
                f"Test data contains invalid {model_name} predictions."
            )

        nonzero_actual = actual.ne(0)
        if not nonzero_actual.any():
            raise ValueError(
                "MAPE cannot be calculated because all actual quantities are zero."
            )

        mape = (
            np.abs(
                (actual[nonzero_actual] - predicted[nonzero_actual])
                / actual[nonzero_actual]
            ).mean()
            * 100
        )
        results.extend(
            [
                {
                    "model": model_name,
                    "metric": "mae",
                    "value": mean_absolute_error(actual, predicted),
                },
                {
                    "model": model_name,
                    "metric": "rmse",
                    "value": np.sqrt(mean_squared_error(actual, predicted)),
                },
                {"model": model_name, "metric": "mape", "value": mape},
            ]
        )

    return pd.DataFrame(results)


def plot_store_forecast(
    test_df: pd.DataFrame,
    figure_path: Path,
    store_id: int = 5,
) -> None:
    """Plot actual and XGBoost demand with a heuristic ±15% range."""
    required_columns = {"store_id", "store_location", "hour", "total_qty", "xgb_pred"}
    missing_columns = required_columns.difference(test_df.columns)
    if missing_columns:
        raise ValueError(
            f"Test data is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    store_test = test_df.loc[test_df["store_id"].eq(store_id)].sort_values("hour")
    if store_test.empty:
        raise ValueError(f"No test data found for store {store_id}.")

    hours = store_test["hour"]
    predicted = store_test["xgb_pred"]
    lower_bound = (predicted * 0.85).clip(lower=0)
    upper_bound = (predicted * 1.15).clip(lower=0)
    location = store_test["store_location"].iloc[0]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hours, store_test["total_qty"], label="Actual Demand", marker="o")
    ax.plot(hours, predicted, label="XGBoost Prediction", linestyle="--", marker="x")
    ax.fill_between(
        hours,
        lower_bound,
        upper_bound,
        color="orange",
        alpha=0.2,
        label="±15% Heuristic Range",
    )
    ax.set(
        title=f"Store Forecast and Heuristic Range ({location})",
        xlabel="Hour of Day",
        ylabel="Quantity Sold",
    )
    ax.set_xticks(hours)
    ax.legend()
    fig.tight_layout()

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    test_df = pd.read_csv(TEST_PATH)
    metrics = evaluate_predictions(test_df)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    plot_store_forecast(test_df, FIGURE_PATH)

    print("Phase 5 Evaluation Metrics:")
    print(metrics.to_string(index=False, formatters={"value": "{:.2f}".format}))
    print(f"\nSaved evaluation metrics to: {METRICS_PATH}")
    print(f"Saved Store 5 forecast plot to: {FIGURE_PATH}")
