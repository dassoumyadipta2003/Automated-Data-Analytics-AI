
from pathlib import Path
import sys
import html
import webbrowser

import plotly.io as pio
from plotly.offline import get_plotlyjs

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset

from src.analytics.type_detection import detect_column_types

from src.visualisation.charts import (
    numerical_distribution,
    categorical_distribution,
    correlation_heatmap,
    time_series_plot,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FOLDER = PROJECT_ROOT / "data" / "sample"

REPORT_FOLDER = (
    PROJECT_ROOT / "reports" / "visualisations"
)

REPORT_FILE = (
    REPORT_FOLDER / "all_datasets_visualisation_report.html"
)


def add_chart(sections, title, figure):

    sections.append(
        f"<h3>{html.escape(title)}</h3>"
        + pio.to_html(
            figure,
            full_html=False,
            include_plotlyjs=False,
            config={"responsive": True},
        )
    )


def validate_dataset(file_path, sections):

    print("\n" + "=" * 65)
    print("DATASET:", file_path.name)
    print("=" * 65)

    df = load_dataset(str(file_path))
    detected = detect_column_types(df)

    numeric_columns = detected["numeric_columns"]

    categorical_columns = (
        detected["categorical_columns"]
        + detected["binary_columns"]
    )

    datetime_columns = detected["datetime_columns"]

    sections.append(
        f"<h2>{html.escape(file_path.name)}</h2>"
        f"<p>Dataset shape: {df.shape}</p>"
    )

    chart_count = 0

    # 1. Numerical distribution charts
    if numeric_columns:

        column = numeric_columns[0]

        for plot_type in ["histogram", "box"]:

            figure = numerical_distribution(
                df, column, plot_type
            )

            add_chart(
                sections,
                f"{column} - {plot_type}",
                figure
            )

            print(f"{plot_type}: PASS")
            chart_count += 1

    # 2. Categorical distribution
    if categorical_columns:

        column = categorical_columns[0]

        figure = categorical_distribution(
            df, column
        )

        add_chart(
            sections,
            f"{column} - categorical distribution",
            figure
        )

        print("Categorical distribution: PASS")
        chart_count += 1

    # 3. Correlation heatmap
    if len(numeric_columns) >= 2:

        figure = correlation_heatmap(df)

        add_chart(
            sections,
            "Correlation heatmap",
            figure
        )

        print("Correlation heatmap: PASS")
        chart_count += 1

    # 4. Time-series chart
    if datetime_columns and numeric_columns:

        date_column = datetime_columns[0]
        value_column = numeric_columns[0]

        figure = time_series_plot(
            df,
            date_column,
            value_column,
            frequency="ME"
        )

        add_chart(
            sections,
            f"{value_column} over time",
            figure
        )

        print("Time-series chart: PASS")
        chart_count += 1

    if chart_count == 0:
        raise ValueError(
            "No suitable visualizations could be generated."
        )

    sections.append("<hr>")

    print("Total charts generated:", chart_count)

    return chart_count


def main():

    REPORT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(DATA_FOLDER.glob("*.csv"))

    if not files:
        print("No datasets found.")
        return

    print(f"\nFound {len(files)} datasets.")

    sections = []
    total_charts = 0
    passed_datasets = 0

    for file_path in files:

        try:
            chart_count = validate_dataset(
                file_path, sections
            )

            total_charts += chart_count
            passed_datasets += 1

            print("VALIDATION: PASS")

        except Exception as error:

            print("VALIDATION: FAILED")
            print("Error:", error)

            sections.append(
                f"<h2>{html.escape(file_path.name)}</h2>"
                f"<p>Visualization failed: "
                f"{html.escape(str(error))}</p>"
                "<hr>"
            )

    report_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Analytics Visualization Report</title>

        <script>{get_plotlyjs()}</script>

        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 35px;
                background: #f7f8fa;
                color: #222;
            }}

            h1 {{
                color: #263859;
            }}

            h2 {{
                margin-top: 45px;
                color: #344b70;
            }}

            h3 {{
                margin-top: 30px;
            }}

            .summary {{
                background: white;
                padding: 20px;
                border-radius: 8px;
                margin-bottom: 30px;
            }}
        </style>
    </head>

    <body>

        <h1>Automated Data Analytics</h1>
        <h2>Visualization Report</h2>

        <div class="summary">
            <p>Datasets found: {len(files)}</p>
            <p>Datasets passed: {passed_datasets}</p>
            <p>Total charts generated: {total_charts}</p>
        </div>

        {''.join(sections)}

    </body>
    </html>
    """

    REPORT_FILE.write_text(
        report_html,
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("VISUALIZATION VALIDATION FINISHED")
    print("=" * 65)

    print("Datasets passed:", passed_datasets, "/", len(files))
    print("Total charts generated:", total_charts)
    print("Report saved to:", REPORT_FILE)

    if passed_datasets == len(files):
        print("\nALL DATASETS PASSED!")

        webbrowser.open(
            REPORT_FILE.resolve().as_uri()
        )


if __name__ == "__main__":
    main()
