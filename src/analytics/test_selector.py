
from itertools import combinations

import pandas as pd
import numpy as np

from src.analytics.type_detection import detect_column_types


MISSING_TOKENS = {
    "", "NA", "N/A", "NULL", "NONE", "NAN",
    "UNKNOWN", "ERROR"
}

MIN_GROUP_SIZE = 10
MAX_CATEGORIES = 10


def _clean_series(series):
    """Normalize placeholders and missing values for selection."""
    result = series.copy()

    if pd.api.types.is_object_dtype(result) or pd.api.types.is_string_dtype(result):
        result = result.astype("string").str.strip()
        result = result.mask(
            result.str.upper().isin(MISSING_TOKENS)
        )

    return result


def _numeric_candidates(df, detected):
    """Return usable numeric columns, excluding identifiers."""
    candidates = []

    for column in detected["numeric_columns"]:
        values = pd.to_numeric(
            _clean_series(df[column]), errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if len(values) >= 3 and values.nunique() >= 2:
            candidates.append(column)

    return candidates


def _categorical_candidates(df, detected):
    """Return usable categorical and binary columns."""
    candidates = []

    columns = (
        detected["categorical_columns"]
        + detected["binary_columns"]
    )

    for column in columns:
        values = _clean_series(df[column]).dropna()
        unique_count = values.nunique()

        if 2 <= unique_count <= MAX_CATEGORIES:
            candidates.append(column)

    return candidates


def _group_sizes(df, column, value_column=None):
    """Get valid observations per category."""
    data = pd.DataFrame({
        "group": _clean_series(df[column])
    })

    if value_column is not None:
        data["value"] = pd.to_numeric(
            _clean_series(df[value_column]),
            errors="coerce"
        )
        data["value"] = data["value"].replace(
            [np.inf, -np.inf], np.nan
        )
        data = data.dropna()
        return data.groupby("group")["value"].size()

    return data["group"].value_counts()


def _choose_numeric_column(df, candidates):
    """Prefer numeric columns with good completeness and variation."""
    if not candidates:
        return None

    def score(column):
        values = pd.to_numeric(
            _clean_series(df[column]), errors="coerce"
        )
        completeness = values.notna().mean()
        variation = values.nunique(dropna=True)
        return completeness, variation

    return max(candidates, key=score)


def _choose_group_column(df, candidates, required_groups=None):
    """Prefer balanced groups with sufficient observations."""
    suitable = []

    for column in candidates:
        sizes = _group_sizes(df, column)

        if required_groups is not None and len(sizes) != required_groups:
            continue

        if len(sizes) < 2 or (sizes < MIN_GROUP_SIZE).any():
            continue

        # Prefer groups with less extreme imbalance.
        balance = sizes.min() / sizes.max()

        suitable.append((column, balance, len(sizes)))

    if not suitable:
        return None

    suitable.sort(
        key=lambda item: (item[1], -item[2]),
        reverse=True
    )

    return suitable[0][0]


def select_statistical_tests(df):
    """
    Recommend statistical tests using detected column types
    and basic sample-size/cardinality checks.

    Returns:
        {
            "recommended_tests": [...],
            "skipped_tests": [...]
        }
    """
    if df.empty:
        raise ValueError("Cannot select tests for an empty dataset.")

    detected = detect_column_types(df)

    numeric_columns = _numeric_candidates(df, detected)
    categorical_columns = _categorical_candidates(df, detected)

    recommended = []
    skipped = []

    numeric_column = _choose_numeric_column(
        df, numeric_columns
    )

    # 1. Numeric vs numeric: correlation
    if len(numeric_columns) >= 2:
        pairs = list(combinations(numeric_columns, 2))

        # Choose the pair with the best combined completeness.
        pairs.sort(
            key=lambda pair: (
                min(
                    df[pair[0]].notna().mean(),
                    df[pair[1]].notna().mean()
                )
            ),
            reverse=True
        )

        x, y = pairs[0]

        recommended.append({
            "test_type": "correlation",
            "columns": [x, y],
            "methods": ["pearson", "spearman"],
            "reason": "Two numeric columns with variation detected."
        })
    else:
        skipped.append({
            "test_type": "correlation",
            "reason": "At least two usable numeric columns are required."
        })

    # 2. Numeric vs binary: two-group comparison
    binary_group = _choose_group_column(
        df, categorical_columns, required_groups=2
    )

    if numeric_column and binary_group:
        sizes = _group_sizes(
            df, binary_group, numeric_column
        )

        if len(sizes) == 2 and (sizes >= MIN_GROUP_SIZE).all():
            recommended.append({
                "test_type": "two_group_comparison",
                "columns": [numeric_column, binary_group],
                "methods": ["welch_t_test", "mann_whitney"],
                "reason": "Numeric variable and two sufficiently large groups."
            })
        else:
            skipped.append({
                "test_type": "two_group_comparison",
                "columns": [numeric_column, binary_group],
                "reason": "Each group needs at least 10 valid observations."
            })
    else:
        skipped.append({
            "test_type": "two_group_comparison",
            "reason": "No suitable numeric column and binary grouping column found."
        })

    # 3. Numeric vs 3+ categorical groups
    multi_group = _choose_group_column(
        df, categorical_columns
    )

    if multi_group and numeric_column:
        sizes = _group_sizes(
            df, multi_group, numeric_column
        )

        if len(sizes) >= 3 and (sizes >= MIN_GROUP_SIZE).all():
            recommended.append({
                "test_type": "multiple_group_comparison",
                "columns": [numeric_column, multi_group],
                "methods": ["one_way_anova", "kruskal_wallis"],
                "reason": "Numeric variable and at least three sufficiently large groups."
            })
        else:
            skipped.append({
                "test_type": "multiple_group_comparison",
                "columns": [numeric_column, multi_group],
                "reason": "At least three groups with 10 valid observations each are required."
            })
    else:
        skipped.append({
            "test_type": "multiple_group_comparison",
            "reason": "No suitable numeric and multi-group combination found."
        })

    # 4. Categorical vs categorical: chi-square
    categorical_pairs = list(
        combinations(categorical_columns, 2)
    )

    selected_pair = None

    for column_a, column_b in categorical_pairs:
        data = pd.DataFrame({
            "a": _clean_series(df[column_a]),
            "b": _clean_series(df[column_b])
        }).dropna()

        table = pd.crosstab(data["a"], data["b"])

        if table.shape[0] < 2 or table.shape[1] < 2:
            continue

        if table.shape[0] > MAX_CATEGORIES or table.shape[1] > MAX_CATEGORIES:
            continue

        expected = (
            np.outer(table.sum(axis=1), table.sum(axis=0))
            / table.to_numpy().sum()
        )

        # Conservative screening: all expected counts >= 5.
        if (expected >= 5).all():
            selected_pair = (column_a, column_b)
            break

    if selected_pair:
        recommended.append({
            "test_type": "categorical_association",
            "columns": list(selected_pair),
            "methods": ["chi_square"],
            "reason": "Categorical pair passes the expected-frequency screening check."
        })
    else:
        skipped.append({
            "test_type": "categorical_association",
            "reason": "No categorical pair passed the expected-frequency screening check."
        })

    return {
        "recommended_tests": recommended,
        "skipped_tests": skipped
    }
