
import pandas as pd

from src.analytics.type_detection import detect_column_types


MISSING_TOKENS = {
    "",
    "NA",
    "N/A",
    "NULL",
    "NONE",
    "NAN",
    "UNKNOWN",
    "ERROR",
}


def detect_missing_values(df: pd.DataFrame) -> dict:
    """
    Detect actual missing cells and common missing-value
    placeholders without modifying the original DataFrame.
    """

    report = {}

    for column in df.columns:
        series = df[column]

        actual_missing = int(series.isna().sum())

        placeholder_mask = (
            series.astype("string")
            .str.strip()
            .str.upper()
            .isin(MISSING_TOKENS)
        )

        placeholder_count = int(
            (placeholder_mask & series.notna()).sum()
        )

        report[column] = {
            "actual_missing": actual_missing,
            "placeholder_values": placeholder_count,
            "total_missing_or_invalid": (
                actual_missing + placeholder_count
            ),
        }

    return report



def normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace common missing-value placeholders with pd.NA.
    The original DataFrame remains unchanged.
    """

    cleaned_df = df.copy()

    for column in cleaned_df.columns:
        if (
            pd.api.types.is_object_dtype(cleaned_df[column])
            or pd.api.types.is_string_dtype(cleaned_df[column])
        ):
            normalized = (
                cleaned_df[column]
                .astype("string")
                .str.strip()
                .str.upper()
            )

            missing_mask = normalized.isin(MISSING_TOKENS)

            cleaned_df.loc[missing_mask, column] = pd.NA

    return cleaned_df


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values using median for numeric columns
    and mode for categorical/binary columns.

    Identifier and datetime columns are left unchanged.
    """

    cleaned_df = df.copy()

    detected = detect_column_types(cleaned_df)

    # Convert detected numeric columns
    for column in detected["numeric_columns"]:
        cleaned_df[column] = pd.to_numeric(
            cleaned_df[column], errors="coerce"
        )

        if cleaned_df[column].notna().any():
            cleaned_df[column] = cleaned_df[column].fillna(
                cleaned_df[column].median()
            )

    # Fill categorical and binary columns with mode
    categorical_columns = (
        detected["categorical_columns"]
        + detected["binary_columns"]
    )

    for column in categorical_columns:
        mode = cleaned_df[column].mode(dropna=True)

        if not mode.empty:
            cleaned_df[column] = cleaned_df[column].fillna(
                mode.iloc[0]
            )

    return cleaned_df



def handle_outliers(
    df: pd.DataFrame,
    method: str = "cap"
) -> tuple[pd.DataFrame, dict]:
    """
    Detect and optionally handle outliers using the IQR method.

    Methods:
        cap: Cap outliers at IQR boundaries.
        remove: Remove rows containing outliers.
        none: Detect only, without modifying values.
    """

    if method not in {"cap", "remove", "none"}:
        raise ValueError(
            "Method must be 'cap', 'remove', or 'none'."
        )

    cleaned_df = df.copy()
    detected = detect_column_types(cleaned_df)

    outlier_report = {}
    rows_to_remove = set()

    for column in detected["numeric_columns"]:
        values = pd.to_numeric(
            cleaned_df[column], errors="coerce"
        )

        valid = values.dropna()

        if len(valid) < 4:
            continue

        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        outlier_count = int(mask.sum())

        outlier_report[column] = {
            "outlier_count": outlier_count,
            "percentage": round(
                outlier_count / len(valid) * 100, 2
            ),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
        }

        if method == "cap":
            cleaned_df[column] = values.clip(
                lower=lower_bound,
                upper=upper_bound
            )

        elif method == "remove":
            rows_to_remove.update(
                cleaned_df.index[mask].tolist()
            )

    if method == "remove":
        cleaned_df = cleaned_df.drop(
            index=list(rows_to_remove)
        )

    return cleaned_df, outlier_report


def generate_cleaning_report(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame
) -> dict:
    """
    Compare original and cleaned datasets and summarize
    the changes made during cleaning.
    """

    original_missing = int(original_df.isna().sum().sum())
    cleaned_missing = int(cleaned_df.isna().sum().sum())

    report = {
        "original_shape": original_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "original_missing_values": original_missing,
        "cleaned_missing_values": cleaned_missing,
        "missing_values_resolved": (
            original_missing - cleaned_missing
        ),
        "original_duplicate_rows": int(
            original_df.duplicated().sum()
        ),
        "cleaned_duplicate_rows": int(
            cleaned_df.duplicated().sum()
        ),
        "rows_removed": len(original_df) - len(cleaned_df),
        "columns_preserved": list(
            original_df.columns
        ) == list(cleaned_df.columns),
    }

    return report


