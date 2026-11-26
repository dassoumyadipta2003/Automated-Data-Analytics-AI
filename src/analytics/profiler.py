
import pandas as pd

from src.analytics.type_detection import (
    detect_column_types,
    convert_numeric_columns,
)


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a dataset profile using automatic column type detection."""

    detected = detect_column_types(df)
    analysis_df = convert_numeric_columns(df, detected)

    numeric_columns = detected["numeric_columns"]
    categorical_columns = (
        detected["categorical_columns"]
        + detected["binary_columns"]
    )

    profile = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "binary_columns": detected["binary_columns"],
        "datetime_columns": detected["datetime_columns"],
        "identifier_columns": detected["identifier_columns"],
        "conversion_report": detected["conversion_report"],
        "missing_values": {},
        "column_statistics": {},
    }

    for column in df.columns:
        original_series = df[column]
        missing_count = int(original_series.isnull().sum())

        profile["missing_values"][column] = {
            "count": missing_count,
            "percentage": round(
                original_series.isnull().mean() * 100, 4
            ),
        }

        if column in numeric_columns:
            series = analysis_df[column].dropna()

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            outliers = (
                (series < q1 - 1.5 * iqr)
                | (series > q3 + 1.5 * iqr)
            )

            profile["column_statistics"][column] = {
                "mean": float(series.mean()) if len(series) else None,
                "median": float(series.median()) if len(series) else None,
                "std": float(series.std()) if len(series) > 1 else None,
                "min": float(series.min()) if len(series) else None,
                "max": float(series.max()) if len(series) else None,
                "outlier_count": int(outliers.sum()),
            }

        elif column in detected["datetime_columns"]:
            dates = pd.to_datetime(
                original_series, errors="coerce"
            ).dropna()

            profile["column_statistics"][column] = {
                "valid_dates": int(len(dates)),
                "invalid_dates": int(
                    original_series.notna().sum() - len(dates)
                ),
                "earliest": str(dates.min()) if len(dates) else None,
                "latest": str(dates.max()) if len(dates) else None,
            }

        else:
            series = original_series.dropna()
            mode = series.mode()

            profile["column_statistics"][column] = {
                "unique_values": int(series.nunique()),
                "most_frequent": (
                    str(mode.iloc[0]) if not mode.empty else None
                ),
            }

    return profile
