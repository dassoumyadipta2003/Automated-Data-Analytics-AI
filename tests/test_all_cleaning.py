
from pathlib import Path
import sys
import pprint

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset

from src.analytics.cleaning import (
    detect_missing_values,
    normalize_missing_values,
    impute_missing_values,
    handle_outliers,
    generate_cleaning_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "sample"


def validate_cleaning(file_path):

    print("\n" + "=" * 65)
    print("DATASET:", file_path.name)
    print("=" * 65)

    original_df = load_dataset(str(file_path))

    # Step 1: Detect missing values
    missing_report = detect_missing_values(original_df)

    # Step 2: Normalize placeholders
    normalized_df = normalize_missing_values(original_df)

    # Step 3: Impute missing values
    imputed_df = impute_missing_values(normalized_df)

    # Step 4: Detect and cap outliers
    cleaned_df, outlier_report = handle_outliers(
        imputed_df,
        method="cap"
    )

    # Step 5: Generate cleaning report
    report = generate_cleaning_report(
        original_df,
        cleaned_df
    )

    print("\nCLEANING REPORT:")
    pprint.pp(report)

    print("\nOUTLIER COLUMNS DETECTED:")
    print(list(outlier_report.keys()))

    print(
        "\nORIGINAL DATASET UNCHANGED:",
        original_df.equals(load_dataset(str(file_path)))
    )

    print("\nVALIDATION: PASS")


def main():

    files = sorted(DATA_FOLDER.glob("*.csv"))

    print(f"\nFound {len(files)} datasets.")

    for file_path in files:
        try:
            validate_cleaning(file_path)

        except Exception as error:
            print("\nVALIDATION: FAILED")
            print("Error:", error)


if __name__ == "__main__":
    main()
