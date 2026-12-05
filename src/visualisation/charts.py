
import pandas as pd
import plotly.express as px

from src.analytics.type_detection import detect_column_types


MISSING_TOKENS = {
    "", "NA", "N/A", "NULL", "NONE", "NAN",
    "UNKNOWN", "ERROR"
}


def numerical_distribution(
    df: pd.DataFrame,
    column: str,
    plot_type: str = "histogram"
):
    """Generate numerical histogram or boxplot."""

    detected = detect_column_types(df)

    if column not in detected["numeric_columns"]:
        raise ValueError(f"{column} is not a numeric column.")

    data = pd.to_numeric(
        df[column], errors="coerce"
    ).dropna()

    if data.empty:
        raise ValueError(f"No valid numeric values in {column}.")

    if plot_type == "histogram":

        # Discrete integer columns get exact frequency bars.
        if (
            data.nunique() <= 15
            and (data % 1 == 0).all()
        ):
            counts = (
                data.value_counts()
                .sort_index()
                .reset_index()
            )
            counts.columns = [column, "Count"]

            fig = px.bar(
                counts,
                x=column,
                y="Count",
                title=f"Distribution of {column}",
                labels={"Count": "Frequency"},
            )

        else:
            fig = px.histogram(
                data,
                x=data,
                title=f"Distribution of {column}",
                labels={"x": column, "count": "Frequency"},
            )

    elif plot_type == "box":

        fig = px.box(
            data,
            y=data,
            title=f"Boxplot of {column}",
            labels={"y": column},
        )

    else:
        raise ValueError(
            "plot_type must be 'histogram' or 'box'."
        )

    fig.update_layout(
        template="plotly_white",
        title_x=0.05,
    )

    return fig


def categorical_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 10
):
    """Generate categorical frequency chart."""

    detected = detect_column_types(df)

    categorical_columns = (
        detected["categorical_columns"]
        + detected["binary_columns"]
    )

    if column not in categorical_columns:
        raise ValueError(
            f"{column} is not a categorical column."
        )

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    series = df[column].dropna().astype("string").str.strip()

    # Exclude missing-value placeholders.
    valid_mask = ~series.str.upper().isin(MISSING_TOKENS)
    series = series[valid_mask]

    counts = (
        series.value_counts()
        .head(top_n)
        .rename_axis(column)
        .reset_index(name="Count")
    )

    if counts.empty:
        raise ValueError(f"No valid values in {column}.")

    fig = px.bar(
        counts,
        x=column,
        y="Count",
        title=f"Distribution of {column}",
        labels={"Count": "Frequency"},
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.05,
    )

    return fig


def correlation_heatmap(df: pd.DataFrame):
    """Generate numerical correlation heatmap."""

    detected = detect_column_types(df)
    numeric_columns = detected["numeric_columns"]

    if len(numeric_columns) < 2:
        raise ValueError(
            "At least two numeric columns are required."
        )

    numeric_df = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    correlation = numeric_df.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Numerical Correlation Heatmap",
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.05,
    )

    return fig


def time_series_plot(
    df: pd.DataFrame,
    date_column: str,
    value_column: str,
    frequency: str = "D"
):
    """Generate time-series line chart."""

    detected = detect_column_types(df)

    if date_column not in detected["datetime_columns"]:
        raise ValueError(
            f"{date_column} is not a detected datetime column."
        )

    if value_column not in detected["numeric_columns"]:
        raise ValueError(
            f"{value_column} is not a detected numeric column."
        )

    if frequency not in {"D", "W", "ME"}:
        raise ValueError(
            "Frequency must be D, W, or ME."
        )

    data = pd.DataFrame({
        "date": pd.to_datetime(
            df[date_column], errors="coerce"
        ),
        "value": pd.to_numeric(
            df[value_column], errors="coerce"
        ),
    }).dropna()

    if data.empty:
        raise ValueError(
            "No valid date and numeric observations."
        )

    data = (
        data.set_index("date")["value"]
        .resample(frequency)
        .mean()
        .dropna()
        .reset_index()
    )

    if data.empty:
        raise ValueError(
            "No data available after resampling."
        )

    fig = px.line(
        data,
        x="date",
        y="value",
        markers=True,
        title=f"{value_column} Over Time",
        labels={
            "date": date_column,
            "value": value_column,
        },
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.05,
    )

    return fig

def grouped_numeric_bar_chart(
    df: pd.DataFrame,
    group_by_column: str,
    value_column: str,
    aggregation: str = "sum",
    top_n: int = 100,
    ascending: bool = False,
):
    """Plot an aggregated numeric measure for each categorical group.

    The chart is calculated directly from the active DataFrame so it does
    not depend on a previous group_aggregate tool result.
    """

    detected = detect_column_types(df)
    categorical_columns = (
        detected["categorical_columns"] + detected["binary_columns"]
    )

    if group_by_column not in categorical_columns:
        raise ValueError(
            f"{group_by_column} is not a detected categorical or binary column."
        )
    if value_column not in detected["numeric_columns"]:
        raise ValueError(f"{value_column} is not a detected numeric column.")
    if group_by_column == value_column:
        raise ValueError("Grouping and value columns must be different.")
    if aggregation not in {"sum", "mean", "median", "min", "max", "count"}:
        raise ValueError(
            "aggregation must be sum, mean, median, min, max, or count."
        )
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= 1000:
        raise ValueError("top_n must be an integer between 1 and 1000.")
    if not isinstance(ascending, bool):
        raise ValueError("ascending must be a boolean.")

    working = df[[group_by_column, value_column]].copy()
    working[group_by_column] = (
        working[group_by_column].astype("string").str.strip()
    )
    valid_group = (
        working[group_by_column].notna()
        & ~working[group_by_column].str.upper().isin(MISSING_TOKENS)
    )
    working = working.loc[valid_group].copy()
    working[value_column] = pd.to_numeric(
        working[value_column], errors="coerce"
    )
    working = working.dropna(subset=[value_column])

    if working.empty:
        raise ValueError("No valid grouped numeric observations are available.")

    grouped = working.groupby(group_by_column, dropna=True)[value_column]
    if aggregation == "count":
        aggregated = grouped.count()
    else:
        aggregated = getattr(grouped, aggregation)()

    aggregated = aggregated.sort_values(
        ascending=ascending, kind="stable"
    ).head(top_n)

    if aggregated.empty:
        raise ValueError("No category aggregates are available to plot.")

    plot_data = aggregated.rename("aggregate_value").reset_index()

    fig = px.bar(
        plot_data,
        x=group_by_column,
        y="aggregate_value",
        text="aggregate_value",
        title=f"{aggregation.title()} {value_column} by {group_by_column}",
        labels={
            group_by_column: group_by_column,
            "aggregate_value": f"{aggregation.title()} {value_column}",
        },
        category_orders={
            group_by_column: plot_data[group_by_column].astype(str).tolist()
        },
    )
    fig.update_traces(
        texttemplate="%{text:,.2f}",
        textposition="outside",
        cliponaxis=False,
    )
    fig.update_layout(
        template="plotly_white",
        title_x=0.05,
        xaxis_title=group_by_column,
        yaxis_title=f"{aggregation.title()} {value_column}",
        uniformtext_minsize=8,
        uniformtext_mode="hide",
    )
    return fig

