from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "outputs" / "cleaned_transactions.csv"
FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "hourly_transactions.png"


def plot_hourly_transactions(input_path: Path, figure_path: Path) -> pd.Series:
    """Save a count plot of transactions by hour and return the hourly counts."""
    df = pd.read_csv(input_path)
    hour_column = "transaction_hour"
    if hour_column not in df.columns:
        if "transaction_time" not in df.columns:
            raise ValueError(
                "Input data must include transaction_hour or transaction_time."
            )
        parsed_time = pd.to_datetime(
            df["transaction_time"].astype(str).str.strip(),
            format="%H:%M:%S",
            errors="coerce",
        )
        if parsed_time.isna().any():
            invalid_count = int(parsed_time.isna().sum())
            raise ValueError(f"Found {invalid_count} invalid transaction_time values.")
        df[hour_column] = parsed_time.dt.hour

    hourly_counts = df[hour_column].value_counts().sort_index()
    if hourly_counts.empty:
        raise ValueError("No transaction rows are available to plot.")

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(
        data=df,
        x=hour_column,
        order=hourly_counts.index.tolist(),
        color=sns.color_palette("Blues_d", n_colors=1)[0],
        ax=ax,
    )
    ax.set(
        title="Transaction Volume by Hour of Day (Rush Hour Detection)",
        xlabel="Hour of Day",
        ylabel="Transaction Count",
    )
    fig.tight_layout()
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)

    return hourly_counts


if __name__ == "__main__":
    counts = plot_hourly_transactions(INPUT_PATH, FIGURE_PATH)
    peak_hour = int(counts.idxmax())
    print(f"Saved hourly transaction chart to: {FIGURE_PATH}")
    print(f"Peak transaction hour: {peak_hour}:00 ({int(counts.max())} transactions)")
