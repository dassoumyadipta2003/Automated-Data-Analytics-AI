
from pathlib import Path
import sys
import json

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset
from src.analytics.profiler import profile_dataset


if __name__ == "__main__":
    file_path = input("Enter dataset path: ").strip().strip('"')

    df = load_dataset(file_path)

    print("\nDATASET LOADED:", df.shape)

    report = profile_dataset(df)

    print("\nNUMERICAL COLUMNS:")
    print(report["numeric_columns"])

    print("\nCATEGORICAL COLUMNS:")
    print(report["categorical_columns"])

    print("\nDUPLICATE ROWS:")
    print(report["duplicate_rows"])

    print("\nMISSING VALUES:")
    print(json.dumps(report["missing_values"], indent=4))

    print("\nCOLUMN STATISTICS:")
    print(json.dumps(report["column_statistics"], indent=4))
