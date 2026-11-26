
import pandas as pd
import numpy as np


def detect_column_types(df: pd.DataFrame) -> dict:
    """
    Automatically identify numeric, categorical, binary,
    datetime and identifier columns, including numeric
    values stored as text.
    """

    result = {
        "numeric_columns": [],
        "categorical_columns": [],
        "binary_columns": [],
        "datetime_columns": [],
        "identifier_columns": [],
        "conversion_report": {},
    }

    for column in df.columns:

        series = df[column]
        name = column.lower().replace("_", "").replace(" ", "")

        # Identifier detection
        if (
            name.endswith("id")
            or name in {"id", "index"}
        ):
            result["identifier_columns"].append(column)
            continue

        # Datetime detection
        if (
            pd.api.types.is_datetime64_any_dtype(series)
            or any(word in name for word in ["date", "timestamp"])
        ):
            converted_date = pd.to_datetime(
                series, errors="coerce"
            )

            if converted_date.notna().mean() >= 0.5:
                result["datetime_columns"].append(column)
                continue

        # Numeric detection, including text numbers
        converted_numeric = pd.to_numeric(
            series, errors="coerce"
        )

        valid_ratio = (
            converted_numeric.notna().sum() /
            max(series.notna().sum(), 1)
        )

        if valid_ratio >= 0.70 and converted_numeric.nunique() > 2:

            result["numeric_columns"].append(column)

            result["conversion_report"][column] = {
                "original_dtype": str(series.dtype),
                "detected_dtype": "numeric",
                "valid_numeric_values": int(
                    converted_numeric.notna().sum()
                ),
                "invalid_values": int(
                    series.notna().sum() -
                    converted_numeric.notna().sum()
                ),
            }

        elif converted_numeric.notna().mean() >= 0.70 and (
            converted_numeric.nunique() <= 2
        ):
            result["binary_columns"].append(column)

        elif series.nunique(dropna=True) == 2:
            result["binary_columns"].append(column)

        else:
            result["categorical_columns"].append(column)

    return result


def convert_numeric_columns(df: pd.DataFrame, detected_types: dict):
    """
    Return a copy with detected numeric columns converted.
    Original dataset remains unchanged.
    """

    cleaned_df = df.copy()

    for column in detected_types["numeric_columns"]:
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column], errors="coerce"
        )

    return cleaned_df
