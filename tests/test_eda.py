
from pathlib import Path
import sys
import pprint

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset
from src.analytics.eda import generate_eda_report


if __name__ == "__main__":

    file_path = input("Enter dataset path: ").strip().strip('"')

    df = load_dataset(file_path)

    print("\nDATASET LOADED:", df.shape)

    report = generate_eda_report(df)

    print("\n========== DATASET OVERVIEW ==========")
    pprint.pp(report["dataset_overview"])

    print("\n========== NUMERICAL ANALYSIS ==========")
    pprint.pp(report["numerical_analysis"])

    print("\n========== CATEGORICAL ANALYSIS ==========")
    pprint.pp(report["categorical_analysis"])

    print("\n========== CORRELATION MATRIX ==========")
    pprint.pp(report["correlation_matrix"])

    print("\nEDA COMPLETED SUCCESSFULLY!")
