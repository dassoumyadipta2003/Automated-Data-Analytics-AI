
import json
from typing import Any

import pandas as pd
from langchain_core.tools import StructuredTool

from src.analytics.cleaning import (
    detect_missing_values,
    normalize_missing_values,
    impute_missing_values,
    handle_outliers,
    generate_cleaning_report,
)
from src.analytics.eda import generate_eda_report
from src.analytics.profiler import profile_dataset
from src.analytics.statistics import (
    correlation_test,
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
    # 3. STATISTICAL TEST SELECTION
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
    # 4. STATISTICAL TESTS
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
    # 5. DATA CLEANING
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
    # 6. VISUALIZATION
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

    return [
        profile,
        eda,
        test_selection,
        correlation,
        t_test,
        mann_whitney,
        chi_square,
        anova,
        kruskal,
        missing_values,
        normalize_missing,
        impute_missing,
        outliers,
        cleaning_report,
        numerical_chart,
        categorical_chart,
        heatmap,
        time_series,
    ]
