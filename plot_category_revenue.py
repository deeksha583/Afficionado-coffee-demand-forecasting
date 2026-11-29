from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "outputs" / "cleaned_transactions.csv"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "category_summary.csv"
FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "category_revenue.png"


def summarize_category_revenue(input_path: Path) -> pd.DataFrame:
    """Aggregate total revenue and units sold by product category."""
    df = pd.read_csv(input_path)
    required_columns = {"product_category", "total_revenue", "transaction_qty"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Input data is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    return (
        df.groupby("product_category")
        .agg(
            total_revenue=("total_revenue", "sum"),
            units_sold=("transaction_qty", "sum"),
        )
        .reset_index()
        .sort_values(by="total_revenue", ascending=False)
    )


def plot_category_revenue(category_summary: pd.DataFrame, figure_path: Path) -> None:
    """Save a bar chart comparing revenue across product categories."""
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=category_summary,
        x="product_category",
        y="total_revenue",
        hue="product_category",
        palette="crest",
        legend=False,
        ax=ax,
    )
    ax.set(
        title="Total Revenue by Product Category",
        xlabel="Product Category",
        ylabel="Total Revenue ($)",
    )
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    category_summary = summarize_category_revenue(INPUT_PATH)
    print("Product Category Breakdown:")
    print(category_summary.to_string(index=False))

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    category_summary.to_csv(SUMMARY_PATH, index=False)
    plot_category_revenue(category_summary, FIGURE_PATH)
    print(f"\nSaved category summary to: {SUMMARY_PATH}")
    print(f"Saved category revenue chart to: {FIGURE_PATH}")
