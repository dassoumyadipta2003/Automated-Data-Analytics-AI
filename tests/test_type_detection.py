
from pathlib import Path
import sys
import pprint

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset
from src.analytics.type_detection import (
    detect_column_types,
    convert_numeric_columns,
)


if __name__ == "__main__":

    file_path = input("Enter dataset path: ").strip().strip('"')

    df = load_dataset(file_path)

    detected = detect_column_types(df)

    print("\n========== DETECTED COLUMN TYPES ==========")
    pprint.pp(detected)

    converted_df = convert_numeric_columns(df, detected)

    print("\n========== CONVERTED DATA TYPES ==========")
    print(converted_df.dtypes)

    print("\nTYPE DETECTION COMPLETED!")
