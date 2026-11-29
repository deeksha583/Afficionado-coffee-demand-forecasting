from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "outputs" / "cleaned_transactions.csv"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "store_summary.csv"
FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "store_revenue.png"


def summarize_store_performance(input_path: Path) -> pd.DataFrame:
    """Aggregate transaction revenue and basket size by store location."""
    df = pd.read_csv(input_path)
    required_columns = {
        "store_location",
        "total_revenue",
        "transaction_id",
        "transaction_qty",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Input data is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    return (
        df.groupby("store_location")
        .agg(
            total_revenue=("total_revenue", "sum"),
            total_transactions=("transaction_id", "count"),
            avg_basket_size=("transaction_qty", "mean"),
        )
        .reset_index()
    )


def plot_store_revenue(store_summary: pd.DataFrame, figure_path: Path) -> None:
    """Save a bar chart comparing total revenue across store locations."""
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=store_summary,
        x="store_location",
        y="total_revenue",
        hue="store_location",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set(
        title="Total Revenue by Store Location",
        xlabel="Store Location",
        ylabel="Total Revenue ($)",
    )
    fig.tight_layout()
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    store_summary = summarize_store_performance(INPUT_PATH)
    print("Store-Level Performance Summary:")
    print(store_summary.to_string(index=False))

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    store_summary.to_csv(SUMMARY_PATH, index=False)
    plot_store_revenue(store_summary, FIGURE_PATH)
    print(f"\nSaved store summary to: {SUMMARY_PATH}")
    print(f"Saved store revenue chart to: {FIGURE_PATH}")
