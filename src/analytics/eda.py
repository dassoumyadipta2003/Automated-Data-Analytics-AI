
import pandas as pd

from src.analytics.type_detection import (
    detect_column_types,
    convert_numeric_columns,
)


def generate_eda_report(df: pd.DataFrame) -> dict:
    """Generate automated EDA using detected column types."""

    detected = detect_column_types(df)
    analysis_df = convert_numeric_columns(df, detected)

    numeric_columns = detected["numeric_columns"]
    categorical_columns = (
        detected["categorical_columns"]
        + detected["binary_columns"]
    )

    report = {
        "dataset_overview": {
            "rows": len(df),
            "columns": len(df.columns),
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "binary_columns": detected["binary_columns"],
            "datetime_columns": detected["datetime_columns"],
            "identifier_columns": detected["identifier_columns"],
        },
        "numerical_analysis": {},
        "categorical_analysis": {},
        "datetime_analysis": {},
        "correlation_matrix": {},
    }

    # Numerical analysis
    for column in numeric_columns:
        series = analysis_df[column].dropna()

        if series.empty:
            continue

        report["numerical_analysis"][column] = {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()) if len(series) > 1 else None,
            "min": float(series.min()),
            "max": float(series.max()),
            "skewness": float(series.skew()),
            "kurtosis": float(series.kurt()),
        }

    # Categorical and binary analysis
    for column in categorical_columns:
        series = df[column].dropna()

        report["categorical_analysis"][column] = {
            "unique_values": int(series.nunique()),
            "top_values": {
                str(key): int(value)
                for key, value in series.value_counts().head(10).items()
            },
        }

    # Datetime analysis
    for column in detected["datetime_columns"]:
        dates = pd.to_datetime(
            df[column], errors="coerce"
        ).dropna()

        report["datetime_analysis"][column] = {
            "valid_dates": int(len(dates)),
            "earliest": str(dates.min()) if len(dates) else None,
            "latest": str(dates.max()) if len(dates) else None,
        }

    # Correlation analysis
    if len(numeric_columns) >= 2:
        correlation = analysis_df[numeric_columns].corr()

        report["correlation_matrix"] = {
            col: {
                other_col: (
                    float(value) if pd.notna(value) else None
                )
                for other_col, value in row.items()
            }
            for col, row in correlation.iterrows()
        }

    return report
