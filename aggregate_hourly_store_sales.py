from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "outputs" / "cleaned_transactions.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "hourly_store_sales.csv"
FEATURES_PATH = PROJECT_ROOT / "outputs" / "hourly_store_sales_features.csv"
TRAIN_PATH = PROJECT_ROOT / "outputs" / "hourly_store_sales_train.csv"
TEST_PATH = PROJECT_ROOT / "outputs" / "hourly_store_sales_test.csv"
BASELINE_METRICS_PATH = PROJECT_ROOT / "outputs" / "naive_baseline_metrics.csv"
MODEL_METRICS_PATH = PROJECT_ROOT / "outputs" / "model_metrics.csv"
HOLT_WINTERS_FORECAST_PATH = PROJECT_ROOT / "outputs" / "holt_winters_store_3_forecast.csv"


def aggregate_hourly_store_sales(input_path: Path) -> pd.DataFrame:
    """Aggregate sales by store and hour of day, with the prior clock-hour quantity."""
    df = pd.read_csv(input_path)
    required_columns = {
        "store_id",
        "store_location",
        "transaction_qty",
        "transaction_id",
        "total_revenue",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Input data is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    if "transaction_hour" in df.columns:
        df["hour"] = pd.to_numeric(df["transaction_hour"], errors="coerce")
    elif "transaction_time" in df.columns:
        parsed_time = pd.to_datetime(
            df["transaction_time"].astype(str).str.strip(),
            format="%H:%M:%S",
            errors="coerce",
        )
        df["hour"] = parsed_time.dt.hour
    else:
        raise ValueError(
            "Input data must include transaction_hour or transaction_time."
        )

    if df["hour"].isna().any():
        invalid_count = int(df["hour"].isna().sum())
        raise ValueError(f"Found {invalid_count} invalid transaction hour values.")

    df["hour"] = df["hour"].astype(int)
    hourly_store_sales = (
        df.groupby(["store_id", "store_location", "hour"])
        .agg(
            total_qty=("transaction_qty", "sum"),
            total_rev=("total_revenue", "sum"),
            transaction_count=("transaction_id", "count"),
        )
        .reset_index()
    )
    previous_hour_sales = hourly_store_sales[
        ["store_id", "hour", "total_qty"]
    ].copy()
    previous_hour_sales["hour"] += 1
    previous_hour_sales = previous_hour_sales.rename(
        columns={"total_qty": "lag_1h"}
    )

    hourly_store_sales = hourly_store_sales.merge(
        previous_hour_sales,
        on=["store_id", "hour"],
        how="left",
        validate="one_to_one",
    )
    hourly_store_sales["lag_1h"] = (
        hourly_store_sales["lag_1h"].fillna(0).astype(int)
    )
    hourly_store_sales = hourly_store_sales.sort_values(
        ["store_id", "hour"]
    ).reset_index(drop=True)
    quantity_by_store = hourly_store_sales.groupby("store_id")["total_qty"]
    hourly_store_sales["rolling_mean_3h"] = quantity_by_store.transform(
        lambda quantities: quantities.rolling(window=3, min_periods=1).mean()
    )
    hourly_store_sales["rolling_mean_7h"] = quantity_by_store.transform(
        lambda quantities: quantities.rolling(window=7, min_periods=1).mean()
    )
    hourly_store_sales["rolling_std_3h"] = (
        quantity_by_store.transform(
            lambda quantities: quantities.rolling(window=3, min_periods=1).std()
        )
        .fillna(0)
    )
    return hourly_store_sales


def engineer_time_features(hourly_store_sales: pd.DataFrame) -> pd.DataFrame:
    """Encode store locations and hour of day for downstream modeling."""
    required_columns = {"store_location", "hour"}
    missing_columns = required_columns.difference(hourly_store_sales.columns)
    if missing_columns:
        raise ValueError(
            f"Hourly data is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    encoded_df = pd.get_dummies(
        hourly_store_sales, columns=["store_location"], drop_first=True
    )
    encoded_df["hour_sin"] = np.sin(2 * np.pi * encoded_df["hour"] / 24.0)
    encoded_df["hour_cos"] = np.cos(2 * np.pi * encoded_df["hour"] / 24.0)
    return encoded_df


def split_hourly_store_sales(
    hourly_store_sales: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each store's hour-of-day profile 80/20 for demonstration only."""
    required_columns = {"store_id", "store_location", "hour", "total_qty"}
    missing_columns = required_columns.difference(hourly_store_sales.columns)
    if missing_columns:
        raise ValueError(
            f"Hourly data is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    train_groups = []
    test_groups = []
    for store_id, group in hourly_store_sales.groupby("store_id", sort=True):
        group = group.sort_values("hour")
        split_index = int(len(group) * 0.8)
        if split_index == 0 or split_index == len(group):
            raise ValueError(
                f"Store {store_id} needs at least two hour-of-day rows for an 80/20 split."
            )
        columns = ["store_id", "store_location", "hour", "total_qty"]
        train_groups.append(group.iloc[:split_index][columns])
        test_groups.append(group.iloc[split_index:][columns])

    if not train_groups:
        raise ValueError("No hourly store rows are available to split.")

    return (
        pd.concat(train_groups, ignore_index=True),
        pd.concat(test_groups, ignore_index=True),
    )


def evaluate_naive_baseline(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, float, float]:
    """Predict each test quantity from the prior observed hour for that store."""
    required_columns = {"store_id", "hour", "total_qty"}
    for name, frame in (("Train", train_df), ("Test", test_df)):
        missing_columns = required_columns.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{name} data is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
    if test_df.empty:
        raise ValueError("Test data is empty; baseline metrics cannot be calculated.")

    predictions = []
    for store_id, test_group in test_df.groupby("store_id", sort=True):
        train_group = train_df[train_df["store_id"] == store_id].sort_values("hour")
        if train_group.empty:
            raise ValueError(
                f"Store {store_id} has no training rows for the naive baseline."
            )
        test_group = test_group.sort_values("hour").copy()
        prior_quantities = pd.concat(
            [train_group["total_qty"], test_group["total_qty"]],
            ignore_index=True,
        ).shift(1)
        test_group["naive_pred"] = prior_quantities.iloc[len(train_group) :].to_numpy()
        predictions.append(test_group)

    predicted_test_df = pd.concat(predictions, ignore_index=True)
    errors = (
        predicted_test_df["total_qty"].to_numpy(dtype=float)
        - predicted_test_df["naive_pred"].to_numpy(dtype=float)
    )
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    return predicted_test_df, mae, rmse


def evaluate_xgboost(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, float, float]:
    """Fit an XGBoost regressor on store and hour and score the held-out rows."""
    features = ["store_id", "hour"]
    target = "total_qty"
    required_columns = {*features, target}
    for name, frame in (("Train", train_df), ("Test", test_df)):
        missing_columns = required_columns.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{name} data is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
    if train_df.empty or test_df.empty:
        raise ValueError("Train and test data must both contain rows.")

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    model.fit(train_df[features], train_df[target])
    predictions = model.predict(test_df[features])
    if not np.isfinite(predictions).all():
        raise ValueError("XGBoost produced non-finite predictions.")

    predicted_test_df = test_df.copy()
    predicted_test_df["xgb_pred"] = predictions
    errors = (
        predicted_test_df[target].to_numpy(dtype=float)
        - predicted_test_df["xgb_pred"].to_numpy(dtype=float)
    )
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    return predicted_test_df, mae, rmse


def forecast_store_holt_winters(
    hourly_store_sales: pd.DataFrame, store_id: int = 3, steps: int = 5
) -> pd.DataFrame:
    """Forecast future profile steps for one store using additive-trend smoothing."""
    required_columns = {"store_id", "store_location", "hour", "total_qty"}
    missing_columns = required_columns.difference(hourly_store_sales.columns)
    if missing_columns:
        raise ValueError(
            "Hourly data is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    if steps <= 0:
        raise ValueError("Forecast steps must be greater than zero.")

    store_data = hourly_store_sales.loc[
        hourly_store_sales["store_id"] == store_id
    ].sort_values("hour")
    if store_data.empty:
        raise ValueError(f"No hourly sales data found for store {store_id}.")
    if len(store_data) < 3:
        raise ValueError(
            f"Store {store_id} needs at least three observations to fit the model."
        )
    quantities = pd.to_numeric(store_data["total_qty"], errors="coerce")
    if quantities.isna().any() or not np.isfinite(quantities.to_numpy()).all():
        raise ValueError(f"Store {store_id} has invalid quantity values.")

    fitted_model = ExponentialSmoothing(
        quantities.to_numpy(dtype=float),
        trend="add",
        seasonal=None,
        initialization_method="estimated",
    ).fit()
    forecast_values = fitted_model.forecast(steps=steps)
    return pd.DataFrame(
        {
            "store_id": store_id,
            "store_location": store_data["store_location"].iloc[0],
            "forecast_step": np.arange(1, steps + 1),
            "forecast_qty": np.asarray(forecast_values, dtype=float),
        }
    )


if __name__ == "__main__":
    hourly_store_sales = aggregate_hourly_store_sales(INPUT_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hourly_store_sales.to_csv(OUTPUT_PATH, index=False)
    encoded_df = engineer_time_features(hourly_store_sales)
    encoded_df.to_csv(FEATURES_PATH, index=False)
    train_df, test_df = split_hourly_store_sales(hourly_store_sales)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df, mae_naive, rmse_naive = evaluate_naive_baseline(train_df, test_df)
    test_df, mae_xgb, rmse_xgb = evaluate_xgboost(train_df, test_df)
    test_df.to_csv(TEST_PATH, index=False)
    store_3_forecast = forecast_store_holt_winters(hourly_store_sales)
    store_3_forecast.to_csv(HOLT_WINTERS_FORECAST_PATH, index=False)
    pd.DataFrame(
        {
            "metric": ["mae_naive", "rmse_naive"],
            "value": [mae_naive, rmse_naive],
        }
    ).to_csv(BASELINE_METRICS_PATH, index=False)
    pd.DataFrame(
        {
            "model": ["naive", "naive", "xgboost", "xgboost"],
            "metric": ["mae", "rmse", "mae", "rmse"],
            "value": [mae_naive, rmse_naive, mae_xgb, rmse_xgb],
        }
    ).to_csv(MODEL_METRICS_PATH, index=False)

    print("Hourly Store Aggregation Sample:")
    print(hourly_store_sales.head().to_string(index=False))
    print(f"\nSaved hourly store sales to: {OUTPUT_PATH}")
    print(
        "Demonstration hour-of-day split shapes: "
        f"train={train_df.shape}, test={test_df.shape}"
    )
    print(f"Saved demonstration train split to: {TRAIN_PATH}")
    print(f"Saved demonstration test split with naive predictions to: {TEST_PATH}")
    print(
        f"Naive Baseline -> MAE: {mae_naive:.2f}, RMSE: {rmse_naive:.2f}"
    )
    print(f"Saved baseline metrics to: {BASELINE_METRICS_PATH}")
    print(f"XGBoost Model -> MAE: {mae_xgb:.2f}, RMSE: {rmse_xgb:.2f}")
    print(f"Saved model comparison metrics to: {MODEL_METRICS_PATH}")
    print("Holt-Winters 5-step Forecast for Store 3:")
    print(store_3_forecast["forecast_qty"].to_string(index=False))
    print(f"Saved Holt-Winters forecast to: {HOLT_WINTERS_FORECAST_PATH}")
    print(f"Final Feature-Engineered Dataset Shape: {encoded_df.shape}")
    print(encoded_df.head().to_string(index=False))
    print(f"\nSaved feature-engineered data to: {FEATURES_PATH}")
