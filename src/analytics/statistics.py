
import pandas as pd
import numpy as np
from scipy import stats


DEFAULT_ALPHA = 0.05


# --------------------------------------------------
# 1. VALIDATION AND SHARED HELPERS
# --------------------------------------------------

def _validate_columns(df, columns):
    """Check that the dataset and requested columns exist."""
    if df.empty:
        raise ValueError("The dataset is empty.")

    for column in columns:
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist."
            )


def _validate_alpha(alpha):
    """Validate significance level."""
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")


def _clean_numeric_data(data):
    """Convert numeric columns and remove invalid values."""
    data = data.copy()

    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    return (
        data.replace([np.inf, -np.inf], np.nan)
        .dropna()
    )


def _result(
    test_name,
    statistic,
    p_value,
    sample_size,
    alpha,
    interpretation,
    extra=None
):
    """Return a consistent statistical test result."""
    result = {
        "test": test_name,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "alpha": float(alpha),
        "significant": bool(p_value < alpha),
        "sample_size": int(sample_size),
        "interpretation": interpretation,
    }

    if extra:
        result.update(extra)

    return result


def _interpret_p_value(p_value, alpha=DEFAULT_ALPHA):
    """Interpret statistical significance."""
    if p_value < alpha:
        return (
            f"Statistically significant result at the "
            f"{alpha * 100:.1f}% significance level."
        )

    return (
        f"No statistically significant result at the "
        f"{alpha * 100:.1f}% significance level."
    )


def _effect_strength(value):
    """Provide a basic magnitude label for an effect size."""
    if value is None or not np.isfinite(value):
        return "undefined"

    value = abs(float(value))

    if value < 0.1:
        return "negligible"
    elif value < 0.3:
        return "small"
    elif value < 0.5:
        return "moderate"

    return "large"


def _sample_warnings(sample_size, minimum=30):
    """Generate basic sample-size warnings."""
    warnings = []

    if sample_size < minimum:
        warnings.append(
            f"Small sample size ({sample_size}); "
            "interpret results cautiously."
        )

    return warnings



def _prepare_two_groups(
    df,
    value_column,
    group_column,
    group_a,
    group_b
):
    """Prepare two independent numeric groups safely."""

    _validate_columns(df, [value_column, group_column])

    data = df[[value_column, group_column]].copy()

    # Convert the measurement column to numeric.
    data[value_column] = pd.to_numeric(
        data[value_column],
        errors="coerce"
    )

    # Convert requested group labels when the dataset's
    # grouping column contains numeric values.
    if pd.api.types.is_numeric_dtype(data[group_column]):
        try:
            group_a = pd.to_numeric(group_a, errors="raise")
            group_b = pd.to_numeric(group_b, errors="raise")
        except (ValueError, TypeError):
            raise ValueError(
                f"Group labels must be numeric because "
                f"'{group_column}' contains numeric values."
            )

    # Remove missing and infinite observations.
    data = (
        data.replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    group1 = data.loc[
        data[group_column] == group_a,
        value_column
    ]

    group2 = data.loc[
        data[group_column] == group_b,
        value_column
    ]

    if len(group1) < 2 or len(group2) < 2:
        raise ValueError(
            f"Each group must contain at least 2 valid observations. "
            f"Found {len(group1)} for group {group_a} and "
            f"{len(group2)} for group {group_b}."
        )

    if group1.nunique() < 2 and group2.nunique() < 2:
        raise ValueError(
            "Both groups are constant; comparison is not informative."
        )

    return group1, group2



def _prepare_multiple_groups(
    df,
    value_column,
    group_column
):
    """Prepare numeric observations grouped by category."""
    data = df[[value_column, group_column]].copy()

    data[value_column] = pd.to_numeric(
        data[value_column], errors="coerce"
    )

    data = (
        data.replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    groups = [
        group[value_column].to_numpy()
        for _, group in data.groupby(group_column)
        if len(group) >= 2
    ]

    if len(groups) < 2:
        raise ValueError(
            "At least 2 groups with 2 or more observations "
            "each are required."
        )

    return data, groups


# --------------------------------------------------
# 2. PEARSON / SPEARMAN CORRELATION
# --------------------------------------------------

def correlation_test(
    df,
    column_x,
    column_y,
    method="pearson",
    alpha=DEFAULT_ALPHA
):
    """Calculate Pearson or Spearman correlation."""

    _validate_columns(df, [column_x, column_y])
    _validate_alpha(alpha)

    if method not in {"pearson", "spearman"}:
        raise ValueError(
            "Method must be 'pearson' or 'spearman'."
        )

    data = _clean_numeric_data(
        df[[column_x, column_y]]
    )

    if len(data) < 3:
        raise ValueError(
            "At least 3 valid observations are required."
        )

    if (
        data[column_x].nunique() < 2
        or data[column_y].nunique() < 2
    ):
        raise ValueError(
            "Correlation cannot be calculated for constant columns."
        )

    if method == "pearson":
        statistic, p_value = stats.pearsonr(
            data[column_x],
            data[column_y]
        )
    else:
        statistic, p_value = stats.spearmanr(
            data[column_x],
            data[column_y]
        )

    warnings = _sample_warnings(
        len(data), minimum=30
    )

    return _result(
        test_name=f"{method.capitalize()} correlation",
        statistic=statistic,
        p_value=p_value,
        sample_size=len(data),
        alpha=alpha,
        interpretation=_interpret_p_value(p_value, alpha),
        extra={
            "column_x": column_x,
            "column_y": column_y,
            "correlation_strength": (
                "positive" if statistic > 0
                else "negative" if statistic < 0
                else "none"
            ),
            "effect_size": abs(float(statistic)),
            "effect_strength": _effect_strength(statistic),
            "warnings": warnings,
        }
    )


# --------------------------------------------------
# 3. WELCH'S INDEPENDENT T-TEST
# --------------------------------------------------

def independent_t_test(
    df,
    value_column,
    group_column,
    group_a,
    group_b,
    alpha=DEFAULT_ALPHA
):
    """Compare two independent group means using Welch's t-test."""

    _validate_columns(df, [value_column, group_column])
    _validate_alpha(alpha)

    group1, group2 = _prepare_two_groups(
        df,
        value_column,
        group_column,
        group_a,
        group_b
    )

    statistic, p_value = stats.ttest_ind(
        group1,
        group2,
        equal_var=False
    )

    pooled_scale = np.sqrt(
        (group1.var(ddof=1) + group2.var(ddof=1)) / 2
    )

    cohens_d = (
        float((group1.mean() - group2.mean()) / pooled_scale)
        if pooled_scale > 0 else None
    )

    warnings = (
        _sample_warnings(len(group1), minimum=10)
        + _sample_warnings(len(group2), minimum=10)
    )

    return _result(
        test_name="Welch's independent t-test",
        statistic=statistic,
        p_value=p_value,
        sample_size=len(group1) + len(group2),
        alpha=alpha,
        interpretation=_interpret_p_value(p_value, alpha),
        extra={
            "value_column": value_column,
            "group_column": group_column,
            "group_a": str(group_a),
            "group_b": str(group_b),
            "group_a_mean": float(group1.mean()),
            "group_b_mean": float(group2.mean()),
            "group_a_sample_size": int(len(group1)),
            "group_b_sample_size": int(len(group2)),
            "cohens_d": cohens_d,
            "effect_strength": _effect_strength(cohens_d),
            "warnings": warnings,
        }
    )


# --------------------------------------------------
# 4. MANN-WHITNEY U TEST
# --------------------------------------------------

def mann_whitney_test(
    df,
    value_column,
    group_column,
    group_a,
    group_b,
    alpha=DEFAULT_ALPHA
):
    """Compare two independent groups using Mann-Whitney U."""

    _validate_columns(df, [value_column, group_column])
    _validate_alpha(alpha)

    group1, group2 = _prepare_two_groups(
        df,
        value_column,
        group_column,
        group_a,
        group_b
    )

    statistic, p_value = stats.mannwhitneyu(
        group1,
        group2,
        alternative="two-sided"
    )

    # Rank-biserial correlation effect size.
    effect_size = (
        (2 * statistic) / (len(group1) * len(group2))
    ) - 1

    warnings = (
        _sample_warnings(len(group1), minimum=10)
        + _sample_warnings(len(group2), minimum=10)
    )

    return _result(
        test_name="Mann-Whitney U test",
        statistic=statistic,
        p_value=p_value,
        sample_size=len(group1) + len(group2),
        alpha=alpha,
        interpretation=_interpret_p_value(p_value, alpha),
        extra={
            "value_column": value_column,
            "group_column": group_column,
            "group_a": str(group_a),
            "group_b": str(group_b),
            "group_a_median": float(group1.median()),
            "group_b_median": float(group2.median()),
            "rank_biserial_correlation": float(effect_size),
            "effect_strength": _effect_strength(effect_size),
            "warnings": warnings,
        }
    )


# --------------------------------------------------
# 5. CHI-SQUARE TEST OF INDEPENDENCE
# --------------------------------------------------

def chi_square_test(
    df,
    column_a,
    column_b,
    alpha=DEFAULT_ALPHA
):
    """Test association between two categorical variables."""

    _validate_columns(df, [column_a, column_b])
    _validate_alpha(alpha)

    data = df[[column_a, column_b]].copy()

    # Remove common missing-value placeholders.
    for column in [column_a, column_b]:
        if (
            pd.api.types.is_object_dtype(data[column])
            or pd.api.types.is_string_dtype(data[column])
        ):
            data[column] = data[column].astype("string").str.strip()
            data[column] = data[column].mask(
                data[column].str.upper().isin({
                    "", "NA", "N/A", "NULL", "NONE",
                    "NAN", "UNKNOWN", "ERROR"
                })
            )

    data = data.dropna()

    contingency_table = pd.crosstab(
        data[column_a],
        data[column_b]
    )

    if (
        contingency_table.shape[0] < 2
        or contingency_table.shape[1] < 2
    ):
        raise ValueError(
            "Both columns must contain at least 2 categories."
        )

    if contingency_table.shape[0] > 10 or contingency_table.shape[1] > 10:
        raise ValueError(
            "Too many categories for this automatic Chi-square analysis."
        )

    statistic, p_value, degrees_freedom, expected = (
        stats.chi2_contingency(contingency_table)
    )

    sample_size = int(
        contingency_table.to_numpy().sum()
    )

    min_dimension = min(contingency_table.shape) - 1

    cramers_v = (
        float(
            np.sqrt(
                statistic / (sample_size * min_dimension)
            )
        )
        if sample_size > 0 and min_dimension > 0
        else None
    )

    warnings = []

    if (expected < 5).any():
        warnings.append(
            "Some expected frequencies are below 5; "
            "Chi-square assumptions may be violated."
        )

    if sample_size < 30:
        warnings.extend(
            _sample_warnings(sample_size, minimum=30)
        )

    return _result(
        test_name="Chi-square test of independence",
        statistic=statistic,
        p_value=p_value,
        sample_size=sample_size,
        alpha=alpha,
        interpretation=_interpret_p_value(p_value, alpha),
        extra={
            "column_a": column_a,
            "column_b": column_b,
            "degrees_of_freedom": int(degrees_freedom),
            "cramers_v": cramers_v,
            "effect_strength": _effect_strength(cramers_v),
            "minimum_expected_frequency": float(expected.min()),
            "expected_frequency_warning": bool(
                (expected < 5).any()
            ),
            "warnings": warnings,
        }
    )


# --------------------------------------------------
# 6. ONE-WAY ANOVA
# --------------------------------------------------

def one_way_anova(
    df,
    value_column,
    group_column,
    alpha=DEFAULT_ALPHA
):
    """Compare means across independent groups using ANOVA."""

    _validate_columns(df, [value_column, group_column])
    _validate_alpha(alpha)

    data, groups = _prepare_multiple_groups(
        df,
        value_column,
        group_column
    )

    if any(np.var(group, ddof=1) == 0 for group in groups):
        warnings = [
            "At least one group has zero variance; "
            "interpret ANOVA results cautiously."
        ]
    else:
        warnings = []

    statistic, p_value = stats.f_oneway(*groups)

    total_size = sum(len(group) for group in groups)

    grand_mean = data[value_column].mean()

    ss_between = sum(
        len(group) * (np.mean(group) - grand_mean) ** 2
        for group in groups
    )

    ss_total = np.sum(
        (data[value_column] - grand_mean) ** 2
    )

    eta_squared = (
        float(ss_between / ss_total)
        if ss_total > 0 else None
    )

    warnings.extend(
        _sample_warnings(total_size, minimum=30)
    )

    return _result(
        test_name="One-way ANOVA",
        statistic=statistic,
        p_value=p_value,
        sample_size=total_size,
        alpha=alpha,
        interpretation=_interpret_p_value(p_value, alpha),
        extra={
            "value_column": value_column,
            "group_column": group_column,
            "number_of_groups": len(groups),
            "eta_squared": eta_squared,
            "effect_strength": _effect_strength(eta_squared),
            "warnings": warnings,
        }
    )


# --------------------------------------------------
# 7. KRUSKAL-WALLIS TEST
# --------------------------------------------------

def kruskal_wallis_test(
    df,
    value_column,
    group_column,
    alpha=DEFAULT_ALPHA
):
    """Compare independent groups using Kruskal-Wallis."""

    _validate_columns(df, [value_column, group_column])
    _validate_alpha(alpha)

    data, groups = _prepare_multiple_groups(
        df,
        value_column,
        group_column
    )

    statistic, p_value = stats.kruskal(*groups)

    total_size = sum(len(group) for group in groups)
    number_of_groups = len(groups)

    # Epsilon-squared effect size approximation.
    epsilon_squared = (
        (statistic - number_of_groups + 1)
        / (total_size - number_of_groups)
        if total_size > number_of_groups
        else None
    )

    if epsilon_squared is not None:
        epsilon_squared = float(
            max(0.0, epsilon_squared)
        )

    warnings = _sample_warnings(
        total_size, minimum=30
    )

    return _result(
        test_name="Kruskal-Wallis test",
        statistic=statistic,
        p_value=p_value,
        sample_size=total_size,
        alpha=alpha,
        interpretation=_interpret_p_value(p_value, alpha),
        extra={
            "value_column": value_column,
            "group_column": group_column,
            "number_of_groups": number_of_groups,
            "epsilon_squared": epsilon_squared,
            "effect_strength": _effect_strength(epsilon_squared),
            "warnings": warnings,
        }
    )


# --------------------------------------------------
# 8. BINARY-TARGET CORRELATION (POINT-BISERIAL)
# --------------------------------------------------

def target_correlation(
    df,
    target_column,
    predictor_columns=None,
    exclude_columns=None,
    alpha=DEFAULT_ALPHA,
):
    """Rank numeric predictors by point-biserial correlation with a binary target.

    The target must contain exactly two observed classes. Each predictor is
    analysed on its own complete-case sample, so sample sizes may differ.
    When predictor_columns is omitted, all numeric columns except the target
    and explicitly excluded columns are considered.
    """
    _validate_columns(df, [target_column])
    _validate_alpha(alpha)

    if predictor_columns is not None and not isinstance(
        predictor_columns, (list, tuple, set)
    ):
        raise TypeError("predictor_columns must be a list, tuple, set, or None.")

    if exclude_columns is not None and not isinstance(
        exclude_columns, (list, tuple, set)
    ):
        raise TypeError("exclude_columns must be a list, tuple, set, or None.")

    excluded = set(exclude_columns or [])
    excluded.add(target_column)

    if predictor_columns is None:
        candidates = [
            column for column in df.select_dtypes(include=[np.number]).columns
            if column not in excluded
        ]
    else:
        candidates = list(dict.fromkeys(predictor_columns))
        unknown = [column for column in candidates if column not in df.columns]
        if unknown:
            raise ValueError(f"Predictor columns do not exist: {unknown}")
        candidates = [column for column in candidates if column not in excluded]

    if not candidates:
        raise ValueError("No eligible numerical predictor columns were found.")

    target = df[target_column]
    valid_target = target.dropna()
    classes = list(pd.unique(valid_target))

    if len(classes) != 2:
        raise ValueError(
            f"Target '{target_column}' must contain exactly 2 observed classes; "
            f"found {len(classes)}."
        )

    # Sort homogeneous labels for a stable, documented 0/1 encoding.
    try:
        classes = sorted(classes)
    except TypeError:
        classes = sorted(classes, key=lambda value: str(value))

    encoded_target = target.map({classes[0]: 0, classes[1]: 1})
    results = []
    skipped = []

    for column in candidates:
        numeric_predictor = pd.to_numeric(df[column], errors="coerce")
        paired = pd.DataFrame({
            "predictor": numeric_predictor,
            "target": encoded_target,
        }).replace([np.inf, -np.inf], np.nan).dropna()

        if len(paired) < 3:
            skipped.append({
                "column": column,
                "reason": f"Only {len(paired)} paired valid observations; at least 3 required.",
            })
            continue

        if paired["predictor"].nunique() < 2:
            skipped.append({
                "column": column,
                "reason": "Predictor is constant in the valid sample.",
            })
            continue

        if paired["target"].nunique() != 2:
            skipped.append({
                "column": column,
                "reason": "Only one target class remains after removing missing values.",
            })
            continue

        coefficient, p_value = stats.pointbiserialr(
            paired["target"].to_numpy(dtype=float),
            paired["predictor"].to_numpy(dtype=float),
        )

        if not np.isfinite(coefficient) or not np.isfinite(p_value):
            skipped.append({
                "column": column,
                "reason": "Correlation was undefined for this predictor.",
            })
            continue

        results.append({
            "predictor": column,
            "target": target_column,
            "correlation": float(coefficient),
            "absolute_correlation": abs(float(coefficient)),
            "p_value": float(p_value),
            "significant": bool(p_value < alpha),
            "sample_size": int(len(paired)),
            "correlation_strength": (
                "positive" if coefficient > 0
                else "negative" if coefficient < 0
                else "none"
            ),
            "effect_strength": _effect_strength(coefficient),
        })

    if not results:
        raise ValueError(
            "No eligible predictors could be correlated with the binary target. "
            "Check predictor types, missing values and constant columns."
        )

    results.sort(key=lambda item: item["absolute_correlation"], reverse=True)

    return {
        "test": "Point-biserial correlation against binary target",
        "target_column": target_column,
        "target_encoding": {
            "0": str(classes[0]),
            "1": str(classes[1]),
        },
        "method": "point-biserial",
        "alpha": float(alpha),
        "predictor_count": len(results),
        "results": results,
        "skipped_predictors": skipped,
        "interpretation": (
            "Predictors are ranked by absolute point-biserial correlation. "
            "The sign indicates direction relative to the encoded target; "
            "correlation does not establish causation."
        ),
        "warnings": _sample_warnings(
            min(item["sample_size"] for item in results), minimum=30
        ),
    }
