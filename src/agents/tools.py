
import pandas as pd
from langchain_core.tools import StructuredTool

from src.analytics.cleaning import (
    detect_missing_values,
    missingness_summary,
    normalize_missing_values,
    impute_missing_values,
    handle_outliers,
    generate_cleaning_report,
)
from src.analytics.eda import generate_eda_report
from src.analytics.profiler import profile_dataset
from src.analytics.statistics import (
    correlation_test,
    target_correlation,
    independent_t_test,
    mann_whitney_test,
    chi_square_test,
    one_way_anova,
    kruskal_wallis_test,
)
from src.visualisation.charts import (
    numerical_distribution,
    categorical_distribution,
    correlation_heatmap,
    time_series_plot,
    grouped_numeric_bar_chart,
)
from src.analytics.test_selector import select_statistical_tests


def create_analytics_tools(df: pd.DataFrame) -> list[StructuredTool]:
    """
    Create approved analytics tools for one dataset.

    The dataset is loaded outside the tools and shared through this
    factory. Cleaning operations work on a separate working copy;
    the original DataFrame remains unchanged.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot create analytics tools for an empty dataset.")

    original_df = df.copy(deep=True)
    context = {
        "working_df": df.copy(deep=True)
    }

    def get_df() -> pd.DataFrame:
        return context["working_df"]

    # ---------------------------------------------------------
    # 1. DATASET PROFILING
    # ---------------------------------------------------------

    def profile_tool() -> dict:
        """Profile the dataset and return its structure and quality summary."""
        return profile_dataset(get_df())

    profile = StructuredTool.from_function(
        func=profile_tool,
        name="profile_dataset",
        description=(
            "Profile the currently loaded dataset. Use this to understand "
            "dataset dimensions, column information, data types and quality."
        ),
    )

    # ---------------------------------------------------------
    # 2. EXPLORATORY DATA ANALYSIS
    # ---------------------------------------------------------

    def eda_tool() -> dict:
        """Generate an exploratory data analysis report."""
        return generate_eda_report(get_df())

    eda = StructuredTool.from_function(
        func=eda_tool,
        name="generate_eda_report",
        description=(
            "Generate an EDA report containing numerical summaries, "
            "categorical summaries, datetime analysis and correlations."
        ),
    )

    # ---------------------------------------------------------
    # 3. TOP-N RECORD RETRIEVAL
    # ---------------------------------------------------------

    def top_n_records_tool(
        identifier_column: str,
        value_column: str,
        top_n: int = 10,
    ) -> dict:
        """Retrieve the top N records ranked by a numeric column."""

        current_df = get_df()

        if not isinstance(top_n, int) or isinstance(top_n, bool):
            raise ValueError("top_n must be an integer.")

        if not 1 <= top_n <= 100:
            raise ValueError("top_n must be between 1 and 100.")

        if identifier_column == value_column:
            raise ValueError(
                "Identifier and value columns must be different."
            )

        if not current_df.columns.is_unique:
            raise ValueError(
                "Dataset contains duplicate column names. "
                "Resolve duplicate columns before ranking records."
            )

        if identifier_column not in current_df.columns:
            raise ValueError(
                f"Identifier column '{identifier_column}' "
                "does not exist in the dataset."
            )

        if value_column not in current_df.columns:
            raise ValueError(
                f"Value column '{value_column}' "
                "does not exist in the dataset."
            )

        ranking_df = current_df[
            [identifier_column, value_column]
        ].copy()

        ranking_df[value_column] = pd.to_numeric(
            ranking_df[value_column],
            errors="coerce",
        )

        ranking_df = ranking_df.dropna(
            subset=[identifier_column, value_column]
        )

        ranking_df = ranking_df.sort_values(
            by=value_column,
            ascending=False,
        ).head(top_n)

        records = []

        for _, row in ranking_df.iterrows():
            identifier = row[identifier_column]
            value = row[value_column]

            if hasattr(identifier, "item"):
                identifier = identifier.item()

            if hasattr(value, "item"):
                value = value.item()

            records.append({
                identifier_column: identifier,
                value_column: value,
            })

        return {
            "status": "success",
            "identifier_column": identifier_column,
            "ranking_column": value_column,
            "requested_top_n": top_n,
            "returned_records": len(records),
            "records": records,
        }

    top_n_records = StructuredTool.from_function(
        func=top_n_records_tool,
        name="top_n_records",
        description=(
            "Retrieve the top N actual dataset records ranked by a "
            "numeric column in descending order. Use this when the user "
            "asks for the highest, lowest, top or bottom records, such "
            "as the 10 customers with the highest Total Spend. "
            "Requires identifier_column, value_column and optionally "
            "top_n. Returns the identifier and ranking value for "
            "each matching record."
        ),
    )

    # ---------------------------------------------------------
    # 4. GROUPED AGGREGATION AND RANKING
    # ---------------------------------------------------------

    def group_aggregate_tool(
        group_by_column: str,
        value_column: str,
        aggregation: str = "sum",
        top_n: int = 10,
        ascending: bool = False,
        positive_value: str | None = None,
    ) -> dict:
        """Aggregate a measure by category, including binary outcome rates."""
        current_df = get_df()
        allowed_aggregations = {
            "sum", "mean", "median", "min", "max", "count", "binary_rate"
        }

        if group_by_column not in current_df.columns:
            raise ValueError(f"Grouping column '{group_by_column}' does not exist.")
        if value_column not in current_df.columns:
            raise ValueError(f"Value column '{value_column}' does not exist.")
        if group_by_column == value_column:
            raise ValueError("Grouping and value columns must be different.")
        if aggregation not in allowed_aggregations:
            raise ValueError(
                f"Unsupported aggregation '{aggregation}'. Choose from: "
                f"{sorted(allowed_aggregations)}."
            )
        if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= 100:
            raise ValueError("top_n must be an integer between 1 and 100.")
        if not isinstance(ascending, bool):
            raise ValueError("ascending must be a boolean.")

        working = current_df[[group_by_column, value_column]].copy()
        working = working.dropna(subset=[group_by_column])
        if working.empty:
            raise ValueError(
                f"No valid grouped observations remain for '{group_by_column}'."
            )

        if aggregation == "binary_rate":
            # Keep the original target values so both numeric and string
            # binary encodings can be handled without coercion loss.
            valid_target = working[value_column].dropna()
            classes = list(pd.unique(valid_target))
            if len(classes) != 2:
                raise ValueError(
                    f"'{value_column}' must contain exactly two non-missing "
                    f"classes for binary_rate; found {len(classes)}: "
                    f"{[str(value) for value in classes]}."
                )

            def _same_value(left, right):
                if pd.isna(left) or pd.isna(right):
                    return False
                try:
                    return float(left) == float(right)
                except (TypeError, ValueError):
                    return str(left).strip().casefold() == str(right).strip().casefold()

            if positive_value is not None:
                matches = [value for value in classes if _same_value(value, positive_value)]
                if len(matches) != 1:
                    raise ValueError(
                        f"positive_value '{positive_value}' does not match "
                        f"one of the target classes: {[str(value) for value in classes]}."
                    )
                positive_class = matches[0]
            else:
                positive_tokens = {
                    "1", "true", "yes", "y", "positive", "churn", "churned"
                }
                matches = [
                    value for value in classes
                    if str(value).strip().casefold() in positive_tokens
                ]
                if len(matches) == 1:
                    positive_class = matches[0]
                else:
                    try:
                        numeric_classes = [float(value) for value in classes]
                        positive_class = classes[numeric_classes.index(max(numeric_classes))]
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Cannot infer the positive class for '{value_column}'. "
                            f"Observed classes: {[str(value) for value in classes]}. "
                            "Please specify positive_value explicitly."
                        )

            records = []
            for group_value, group_frame in working.groupby(group_by_column, dropna=True):
                total_customers = int(len(group_frame))
                known = group_frame[value_column].notna()
                known_target_count = int(known.sum())
                positive_count = int(
                    group_frame.loc[known, value_column].map(
                        lambda value: _same_value(value, positive_class)
                    ).sum()
                )
                rate = (
                    (positive_count / known_target_count) * 100.0
                    if known_target_count else None
                )
                if hasattr(group_value, "item"):
                    group_value = group_value.item()
                records.append({
                    group_by_column: group_value,
                    "total_customers": total_customers,
                    "customers_with_known_target": known_target_count,
                    "churned_customers": positive_count,
                    "churn_rate_pct": rate,
                })

            records.sort(
                key=lambda record: (
                    record["churn_rate_pct"] is None,
                    record["churn_rate_pct"] if record["churn_rate_pct"] is not None else 0.0,
                ),
                reverse=not ascending,
            )
            records = records[:top_n]
            return {
                "status": "success",
                "group_by_column": group_by_column,
                "value_column": value_column,
                "aggregation": aggregation,
                "positive_class": str(positive_class),
                "target_classes": [str(value) for value in classes],
                "rate_denominator": "customers_with_known_target",
                "sort_order": "ascending" if ascending else "descending",
                "total_groups": int(working[group_by_column].nunique()),
                "returned_groups": len(records),
                "records": records,
            }

        working[value_column] = pd.to_numeric(working[value_column], errors="coerce")
        working = working.dropna(subset=[value_column])
        if working.empty:
            raise ValueError(
                f"No valid grouped observations remain for '{group_by_column}' "
                f"and numeric measure '{value_column}'."
            )

        grouped = working.groupby(group_by_column, dropna=True)[value_column]
        if aggregation == "count":
            aggregated = grouped.count()
        else:
            aggregated = getattr(grouped, aggregation)()

        ranked = aggregated.sort_values(ascending=ascending, kind="stable").head(top_n)
        records = []
        for group_value, aggregate_value in ranked.items():
            if hasattr(group_value, "item"):
                group_value = group_value.item()
            if hasattr(aggregate_value, "item"):
                aggregate_value = aggregate_value.item()
            records.append({
                group_by_column: group_value,
                f"{aggregation}_{value_column}": float(aggregate_value),
            })

        return {
            "status": "success",
            "group_by_column": group_by_column,
            "value_column": value_column,
            "aggregation": aggregation,
            "sort_order": "ascending" if ascending else "descending",
            "total_groups": int(len(aggregated)),
            "returned_groups": len(records),
            "records": records,
        }

    group_aggregate = StructuredTool.from_function(
        func=group_aggregate_tool,
        name="group_aggregate",
        description=(
            "Aggregate a numeric measure by a categorical/grouping column, "
            "then rank the groups. Use for questions such as total revenue "
            "by product, average spend by customer segment, or top/bottom "
            "categories by sales. Arguments: group_by_column, value_column, "
            "aggregation (sum, mean, median, min, max, count, binary_rate), "
            "top_n (1-100, default 10), ascending (true for lowest/bottom "
            "first; false for highest/top first), and optional positive_value "
            "for binary_rate when the positive class cannot be inferred. "
            "For binary_rate, returns total customers, customers with a known "
            "target, positive-class count, and rate percentage for each group. "
            "This aggregates rows; it is not the same "
            "as top_n_records, which ranks individual records."
        ),
    )

    # ---------------------------------------------------------
    # 5. STATISTICAL TEST SELECTION
    # ---------------------------------------------------------

    def test_selection_tool() -> dict:
        """Recommend suitable statistical tests for the dataset."""
        return select_statistical_tests(get_df())

    test_selection = StructuredTool.from_function(
        func=test_selection_tool,
        name="select_statistical_tests",
        description=(
            "Inspect the dataset and recommend suitable statistical tests "
            "based on detected column types, group sizes and category counts."
        ),
    )

    # ---------------------------------------------------------
    # 5. STATISTICAL TESTS
    # ---------------------------------------------------------

    def correlation_tool(
        column_x: str,
        column_y: str,
        method: str = "pearson",
        alpha: float = 0.05,
    ) -> dict:
        """Test the correlation between two numeric columns."""
        return correlation_test(
            get_df(), column_x, column_y, method=method, alpha=alpha
        )

    correlation = StructuredTool.from_function(
        func=correlation_tool,
        name="correlation_test",
        description=(
            "Run Pearson or Spearman correlation between two numeric columns. "
            "Requires column_x, column_y and optionally method and alpha."
        ),
    )

    def target_correlation_tool(
        target_column: str,
        predictor_columns: list[str] | None = None,
        exclude_columns: list[str] | None = None,
        alpha: float = 0.05,
    ) -> dict:
        """Rank numeric predictors by correlation with a binary target."""
        return target_correlation(
            get_df(),
            target_column=target_column,
            predictor_columns=predictor_columns,
            exclude_columns=exclude_columns,
            alpha=alpha,
        )

    target_correlation_tool_entry = StructuredTool.from_function(
        func=target_correlation_tool,
        name="target_correlation",
        description=(
            "Calculate and rank point-biserial correlations between a binary "
            "target column (for example Churn coded 0/1 or No/Yes) and numeric "
            "predictor columns. Use when the user asks which numerical variables "
            "are most strongly correlated with a binary outcome/target. "
            "Arguments: target_column; optional predictor_columns (list of numeric "
            "predictors), exclude_columns (such as identifiers), and alpha. "
            "Returns predictors ranked by absolute correlation, with coefficients, "
            "p-values and sample sizes. This measures association, not causation."
        ),
    )

    def t_test_tool(
        value_column: str,
        group_column: str,
        group_a: str,
        group_b: str,
        alpha: float = 0.05,
    ) -> dict:
        """Run an independent Welch t-test between two groups."""
        return independent_t_test(
            get_df(),
            value_column,
            group_column,
            group_a,
            group_b,
            alpha=alpha,
        )

    t_test = StructuredTool.from_function(
        func=t_test_tool,
        name="welch_t_test",
        description=(
            "Compare the mean of a numeric variable between two groups "
            "using Welch's independent t-test."
        ),
    )

    def mann_whitney_tool(
        value_column: str,
        group_column: str,
        group_a: str,
        group_b: str,
        alpha: float = 0.05,
    ) -> dict:
        """Run a Mann-Whitney U test between two groups."""
        return mann_whitney_test(
            get_df(),
            value_column,
            group_column,
            group_a,
            group_b,
            alpha=alpha,
        )

    mann_whitney = StructuredTool.from_function(
        func=mann_whitney_tool,
        name="mann_whitney_test",
        description=(
            "Compare two independent groups using the non-parametric "
            "Mann-Whitney U test."
        ),
    )

    def chi_square_tool(
        column_a: str,
        column_b: str,
        alpha: float = 0.05,
    ) -> dict:
        """Test association between two categorical columns."""
        return chi_square_test(
            get_df(), column_a, column_b, alpha=alpha
        )

    chi_square = StructuredTool.from_function(
        func=chi_square_tool,
        name="chi_square_test",
        description=(
            "Test the association between two categorical variables "
            "using the Chi-square test of independence."
        ),
    )

    def anova_tool(
        value_column: str,
        group_column: str,
        alpha: float = 0.05,
    ) -> dict:
        """Compare a numeric variable across three or more groups using ANOVA."""
        return one_way_anova(
            get_df(), value_column, group_column, alpha=alpha
        )

    anova = StructuredTool.from_function(
        func=anova_tool,
        name="one_way_anova",
        description=(
            "Compare the means of a numeric variable across three or more "
            "independent groups using one-way ANOVA."
        ),
    )

    def kruskal_tool(
        value_column: str,
        group_column: str,
        alpha: float = 0.05,
    ) -> dict:
        """Compare three or more groups using the Kruskal-Wallis test."""
        return kruskal_wallis_test(
            get_df(), value_column, group_column, alpha=alpha
        )

    kruskal = StructuredTool.from_function(
        func=kruskal_tool,
        name="kruskal_wallis_test",
        description=(
            "Compare three or more independent groups using the "
            "non-parametric Kruskal-Wallis test."
        ),
    )

    # ---------------------------------------------------------
    # 6. DATA CLEANING
    # ---------------------------------------------------------

    def missing_values_tool() -> dict:
        """Detect missing values and recognized placeholders."""
        return detect_missing_values(get_df())

    missing_values = StructuredTool.from_function(
        func=missing_values_tool,
        name="detect_missing_values",
        description=(
            "Report actual missing values and recognized missing-value "
            "placeholders in each dataset column."
        ),
    )

    def missingness_summary_tool() -> dict:
        """Summarize missingness across rows and complete cases."""
        return missingness_summary(get_df())

    missingness = StructuredTool.from_function(
        func=missingness_summary_tool,
        name="missingness_summary",
        description=(
            "Calculate row-level missingness: total rows and columns, actual "
            "missing cells, number of rows with any actual missing value, "
            "complete rows, rows remaining after dropna, and distribution of "
            "missing cells per affected row. Also reports recognized placeholder "
            "tokens separately. Use this when asked whether missing values occur "
            "in the same rows, how many complete rows exist, or how many rows "
            "would remain after dropping incomplete rows. Does not modify data."
        ),
    )

    def normalize_missing_tool() -> dict:
        """Normalize missing-value placeholders in a working copy."""
        context["working_df"] = normalize_missing_values(
            get_df().copy(deep=True)
        )
        return {
            "status": "success",
            "message": "Missing-value placeholders normalized.",
            "shape": list(get_df().shape),
        }

    normalize_missing = StructuredTool.from_function(
        func=normalize_missing_tool,
        name="normalize_missing_values",
        description=(
            "Normalize recognized missing-value placeholders in the "
            "working dataset. Does not modify the original source dataset."
        ),
    )

    def impute_missing_tool() -> dict:
        """Impute missing values in the working dataset."""
        context["working_df"] = impute_missing_values(
            get_df().copy(deep=True)
        )
        return {
            "status": "success",
            "message": "Missing-value imputation completed.",
            "remaining_missing_values": int(
                get_df().isna().sum().sum()
            ),
        }

    impute_missing = StructuredTool.from_function(
        func=impute_missing_tool,
        name="impute_missing_values",
        description=(
            "Impute missing values in the working dataset using the "
            "project's existing cleaning implementation. Does not modify "
            "the original source dataset."
        ),
    )

    def outlier_tool(method: str = "cap") -> dict:
        """Handle outliers in the working dataset."""
        cleaned_df, report = handle_outliers(
            get_df().copy(deep=True),
            method=method,
        )
        context["working_df"] = cleaned_df
        return {
            "status": "success",
            "method": method,
            "report": report,
        }

    outliers = StructuredTool.from_function(
        func=outlier_tool,
        name="handle_outliers",
        description=(
            "Handle numeric outliers in the working dataset. "
            "Supported methods depend on the cleaning implementation; "
            "the default method is cap. Does not modify the original dataset."
        ),
    )

    def cleaning_report_tool() -> dict:
        """Generate a report comparing the original and working datasets."""
        return generate_cleaning_report(
            original_df.copy(deep=True),
            get_df().copy(deep=True),
        )

    cleaning_report = StructuredTool.from_function(
        func=cleaning_report_tool,
        name="generate_cleaning_report",
        description=(
            "Generate a cleaning report comparing the original dataset "
            "with the current working dataset."
        ),
    )

    # ---------------------------------------------------------
    # 7. VISUALIZATION
    # ---------------------------------------------------------

    def numerical_chart_tool(
        column: str,
        plot_type: str = "histogram",
    ) -> str:
        """Generate a numerical distribution chart."""
        figure = numerical_distribution(
            get_df(), column, plot_type=plot_type
        )
        return figure.to_json()

    numerical_chart = StructuredTool.from_function(
        func=numerical_chart_tool,
        name="numerical_distribution_chart",
        description=(
            "Generate a Plotly distribution chart for a numeric column. "
            "Returns the chart as a JSON string."
        ),
    )

    def categorical_chart_tool(column: str, top_n: int = 10) -> str:
        """Generate a categorical distribution chart."""
        figure = categorical_distribution(
            get_df(), column, top_n=top_n
        )
        return figure.to_json()

    categorical_chart = StructuredTool.from_function(
        func=categorical_chart_tool,
        name="categorical_distribution_chart",
        description=(
            "Generate a Plotly chart showing the most frequent categories "
            "in a categorical column. Returns chart JSON."
        ),
    )

    def heatmap_tool() -> str:
        """Generate a numeric correlation heatmap."""
        figure = correlation_heatmap(get_df())
        return figure.to_json()

    heatmap = StructuredTool.from_function(
        func=heatmap_tool,
        name="correlation_heatmap",
        description=(
            "Generate a Plotly correlation heatmap for numeric dataset "
            "columns. Returns chart JSON."
        ),
    )

    def time_series_tool(
        date_column: str,
        value_column: str,
        frequency: str = "D",
    ) -> str:
        """Generate a time-series chart."""
        figure = time_series_plot(
            get_df(),
            date_column,
            value_column,
            frequency=frequency,
        )
        return figure.to_json()

    time_series = StructuredTool.from_function(
        func=time_series_tool,
        name="time_series_plot",
        description=(
            "Generate a Plotly time-series chart using a date column "
            "and a numeric value column. Returns chart JSON."
        ),
    )

    def grouped_aggregation_bar_chart_tool(
        group_by_column: str,
        value_column: str,
        aggregation: str = "sum",
        top_n: int = 100,
        ascending: bool = False,
    ) -> str:
        """Generate a bar chart of an aggregated numeric measure by category."""
        figure = grouped_numeric_bar_chart(
            get_df(),
            group_by_column=group_by_column,
            value_column=value_column,
            aggregation=aggregation,
            top_n=top_n,
            ascending=ascending,
        )
        return figure.to_json()

    grouped_aggregation_chart = StructuredTool.from_function(
        func=grouped_aggregation_bar_chart_tool,
        name="grouped_aggregation_bar_chart",
        description=(
            "Generate a Plotly bar chart of a numeric measure aggregated by "
            "a categorical or binary column. Use when the user asks to plot "
            "or chart totals, sums, averages, means, medians, minima or maxima "
            "by category/group (for example total Amount by Category). "
            "Arguments: group_by_column, value_column, aggregation "
            "(sum, mean, median, min, max, count), top_n (1-1000; default 100 "
            "to include all categories), ascending (false for highest first). "
            "Returns chart JSON with category order sorted by the aggregate "
            "and visible numeric value labels."
        ),
    )

    return [
        profile,
        eda,
        top_n_records,
        group_aggregate,
        test_selection,
        correlation,
        target_correlation_tool_entry,
        t_test,
        mann_whitney,
        chi_square,
        anova,
        kruskal,
        missing_values,
        missingness,
        normalize_missing,
        impute_missing,
        outliers,
        cleaning_report,
        numerical_chart,
        categorical_chart,
        heatmap,
        time_series,
        grouped_aggregation_chart,
    ]
