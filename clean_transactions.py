from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "Afficionado Coffee Roasters - Transactions.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "cleaned_transactions.csv"


def load_and_clean_data(file_path: Path | str) -> pd.DataFrame:
    """Load, validate, and prepare transaction data from a CSV file."""
    df = pd.read_csv(file_path)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    if "transaction_id" not in df.columns:
        raise ValueError("The input data must include a transaction_id column.")

    print("Missing values per column before cleaning:\n", df.isna().sum())
    initial_count = len(df)
    df = df.dropna().copy()
    print(f"Dropped {initial_count - len(df)} rows with missing values.")

    duplicate_count = int(df.duplicated(subset=["transaction_id"]).sum())
    df = df.drop_duplicates(subset=["transaction_id"]).copy()
    print(f"Removed {duplicate_count} duplicate transactions.")

    integer_columns = [
        "transaction_id",
        "year",
        "store_id",
        "product_id",
        "transaction_qty",
    ]
    for column in integer_columns:
        if column in df.columns:
            df[column] = df[column].astype(int)
    if "unit_price" in df.columns:
        df["unit_price"] = df["unit_price"].astype(float)

    if "transaction_time" in df.columns:
        parsed_time = pd.to_datetime(
            df["transaction_time"].astype(str).str.strip(),
            format="%H:%M:%S",
            errors="coerce",
        )
        invalid_time_count = int(parsed_time.isna().sum())
        if invalid_time_count:
            raise ValueError(
                f"Found {invalid_time_count} invalid transaction_time values."
            )
        df["transaction_time"] = parsed_time.dt.strftime("%H:%M:%S")
        df["transaction_hour"] = parsed_time.dt.hour.astype(int)

    if {"transaction_qty", "unit_price"}.issubset(df.columns):
        df["total_revenue"] = df["transaction_qty"] * df["unit_price"]

    print("\nCleaned Data Summary:")
    print(df.describe(include="all"))
    print(f"\nCleaned dataset shape: {df.shape}")
    return df


if __name__ == "__main__":
    cleaned_df = load_and_clean_data(DEFAULT_INPUT)
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(DEFAULT_OUTPUT, index=False)
    print(f"\nSaved cleaned data to: {DEFAULT_OUTPUT}")
