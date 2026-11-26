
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
)
from src.analytics.cleaning import (
    detect_missing_values,
    normalize_missing_values,
    impute_missing_values,
    handle_outliers,
    generate_cleaning_report,
)

if __name__ == "__main__":

    file_path = input("Enter dataset path: ").strip().strip('"')

    df = load_dataset(file_path)

    # Step 1: Detect missing values
    report = detect_missing_values(df)

    print("\n========== MISSING VALUE REPORT ==========")
    pprint.pp(report)

    # Step 2: Normalize placeholders
    normalized_df = normalize_missing_values(df)

    print("\n========== NORMALIZATION ==========")
    print("Missing before:", int(df.isna().sum().sum()))
    print("Missing after:", int(normalized_df.isna().sum().sum()))

    # Step 3: Impute missing values
    imputed_df = impute_missing_values(normalized_df)

    print("\n========== IMPUTATION ==========")
    print("Missing before imputation:", int(normalized_df.isna().sum().sum()))
    print("Missing after imputation:", int(imputed_df.isna().sum().sum()))

    print("\nOriginal dataset unchanged:", df.equals(load_dataset(file_path)))

        # Step 4: Detect and handle outliers
    outlier_df, outlier_report = handle_outliers(
        imputed_df,
        method="cap"
    )

    print("\n========== OUTLIER DETECTION ==========")
    pprint.pp(outlier_report)

    print("\n========== OUTLIER TREATMENT ==========")
    print("Rows before:", len(imputed_df))
    print("Rows after:", len(outlier_df))
    print("Original dataset unchanged:", df.equals(load_dataset(file_path)))


        # Step 5: Generate cleaning report
    cleaning_report = generate_cleaning_report(
        df,
        outlier_df
    )

    print("\n========== FINAL CLEANING REPORT ==========")
    pprint.pp(cleaning_report)

    print("\nCLEANING TEST COMPLETED!")

    
