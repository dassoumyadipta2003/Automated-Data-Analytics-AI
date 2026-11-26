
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
