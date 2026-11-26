
from pathlib import Path
import sys

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset

from src.visualisation.charts import (
    numerical_distribution,
    categorical_distribution,
    correlation_heatmap,
    time_series_plot,
)


def main():

    file_path = input("Enter dataset path: ").strip().strip('"')
    df = load_dataset(file_path)

    print("\nDATASET:", df.shape)

    # Step 1: Numerical charts
    fig = numerical_distribution(
        df, "Quantity", "histogram"
    )
    fig.show()
    print("Numerical histogram: PASS")

    fig = numerical_distribution(
        df, "Quantity", "box"
    )
    fig.show()
    print("Numerical boxplot: PASS")

    # Step 2: Categorical chart
    fig = categorical_distribution(
        df, "Item"
    )
    fig.show()
    print("Categorical chart: PASS")

    # Step 3: Correlation heatmap
    fig = correlation_heatmap(df)
    fig.show()
    print("Correlation heatmap: PASS")

    # Step 4: Time-series chart
    fig = time_series_plot(
        df,
        "Transaction Date",
        "Total Spent",
        frequency="D"
    )
    fig.show()
    print("Time-series chart: PASS")


if __name__ == "__main__":
    main()
