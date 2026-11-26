
from pathlib import Path
import sys
import pprint
import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset
from src.analytics.profiler import profile_dataset
from src.analytics.eda import generate_eda_report

from src.analytics.test_selector import select_statistical_tests

from src.analytics.statistics import (
    correlation_test,
    independent_t_test,
    mann_whitney_test,
    chi_square_test,
    one_way_anova,
    kruskal_wallis_test,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "sample"
REPORT_FOLDER = PROJECT_ROOT / "reports"
REPORT_FILE = REPORT_FOLDER / "validation_results.txt"



def execute_recommended_test(df, recommendation, method):
    """Execute a selected statistical test using consistent group values."""

    columns = recommendation["columns"]
    test_type = recommendation["test_type"]

    if test_type == "correlation":
        return correlation_test(
            df,
            columns[0],
            columns[1],
            method=method
        )

    if test_type == "two_group_comparison":
        value_column, group_column = columns

        analysis_df = df.copy()

        # Match the selector's placeholder cleaning.
        if (
            analysis_df[group_column].dtype == "object"
            or isinstance(
                analysis_df[group_column].dtype,
                pd.StringDtype
            )
        ):
            analysis_df[group_column] = (
                analysis_df[group_column]
                .astype("string")
                .str.strip()
            )

            analysis_df[group_column] = (
                analysis_df[group_column].mask(
                    analysis_df[group_column].str.upper().isin({
                        "", "NA", "N/A", "NULL", "NONE",
                        "NAN", "UNKNOWN", "ERROR"
                    })
                )
            )

        groups = analysis_df[group_column].dropna().unique()

        if len(groups) != 2:
            raise ValueError(
                f"Expected 2 valid groups, found {len(groups)}."
            )

        if method == "welch_t_test":
            return independent_t_test(
                analysis_df,
                value_column,
                group_column,
                groups[0],
                groups[1]
            )

        if method == "mann_whitney":
            return mann_whitney_test(
                analysis_df,
                value_column,
                group_column,
                groups[0],
                groups[1]
            )

    if test_type == "multiple_group_comparison":
        value_column, group_column = columns

        if method == "one_way_anova":
            return one_way_anova(
                df,
                value_column,
                group_column
            )

        if method == "kruskal_wallis":
            return kruskal_wallis_test(
                df,
                value_column,
                group_column
            )

    if test_type == "categorical_association":
        return chi_square_test(
            df,
            columns[0],
            columns[1]
        )

    raise ValueError(
        f"Unsupported test combination: {test_type}, {method}"
    )



def validate_dataset(file_path):
    """Run ingestion, profiling, EDA and selected statistics."""

    lines = []

    def log(message=""):
        lines.append(str(message))

    log("=" * 75)
    log(f"DATASET: {file_path.name}")
    log("=" * 75)

    # --------------------------------------------------
    # 1. INGESTION
    # --------------------------------------------------

    try:
        df = load_dataset(str(file_path))

        log(f"INGESTION: PASS | Shape: {df.shape}")

    except Exception as error:
        log(f"INGESTION: FAIL | {error}")
        return lines, False

    # --------------------------------------------------
    # 2. PROFILING
    # --------------------------------------------------

    try:
        profile = profile_dataset(df)

        log("\nPROFILING: PASS")
        log(f"Rows: {profile['rows']}")
        log(f"Columns: {profile['columns']}")
        log(f"Duplicates: {profile['duplicate_rows']}")
        log(f"Numeric columns: {profile['numeric_columns']}")
        log(f"Categorical columns: {profile['categorical_columns']}")

    except Exception as error:
        log(f"\nPROFILING: FAIL | {error}")

    # --------------------------------------------------
    # 3. EDA
    # --------------------------------------------------

    try:
        eda = generate_eda_report(df)

        log("\nEDA: PASS")
        log(
            "Numerical analyses: "
            f"{len(eda['numerical_analysis'])}"
        )
        log(
            "Categorical analyses: "
            f"{len(eda['categorical_analysis'])}"
        )
        log(
            "Correlation matrix columns: "
            f"{len(eda['correlation_matrix'])}"
        )

    except Exception as error:
        log(f"\nEDA: FAIL | {error}")

    # --------------------------------------------------
    # 4. AUTOMATIC STATISTICAL TEST SELECTION
    # --------------------------------------------------

    log("\n" + "-" * 65)
    log("AUTOMATIC STATISTICAL TEST SELECTION")
    log("-" * 65)

    try:
        selection = select_statistical_tests(df)

    except Exception as error:
        log(f"TEST SELECTION: FAIL | {error}")
        return lines, True

    recommendations = selection["recommended_tests"]
    skipped_recommendations = selection["skipped_tests"]

    log(f"\nRecommended test combinations: {len(recommendations)}")
    log(f"Skipped test combinations: {len(skipped_recommendations)}")

    # --------------------------------------------------
    # 5. EXECUTE RECOMMENDED TESTS
    # --------------------------------------------------

    test_results = []

    for recommendation in recommendations:

        test_type = recommendation["test_type"]
        columns = recommendation["columns"]
        methods = recommendation["methods"]

        log("\n" + "=" * 60)
        log(f"TEST TYPE: {test_type}")
        log(f"COLUMNS: {columns}")
        log(f"REASON: {recommendation['reason']}")
        log("=" * 60)

        for method in methods:

            try:
                result = execute_recommended_test(
                    df,
                    recommendation,
                    method
                )

                test_results.append({
                    "test": result["test"],
                    "status": "PASS",
                    "details": result
                })

            except Exception as error:

                test_results.append({
                    "test": method,
                    "status": "SKIPPED",
                    "details": str(error)
                })

    # --------------------------------------------------
    # 6. REPORT SKIPPED RECOMMENDATIONS
    # --------------------------------------------------

    log("\n" + "-" * 65)
    log("SKIPPED TEST COMBINATIONS")
    log("-" * 65)

    if skipped_recommendations:
        for item in skipped_recommendations:
            log(f"\nTest type: {item['test_type']}")
            log(f"Columns: {item.get('columns', 'N/A')}")
            log(f"Reason: {item['reason']}")
    else:
        log("No test combinations skipped by the selector.")

    # --------------------------------------------------
    # 7. PRINT TEST RESULTS
    # --------------------------------------------------

    log("\n" + "-" * 65)
    log("STATISTICAL TEST RESULTS")
    log("-" * 65)

    for result in test_results:

        log(f"\n{result['test']}: {result['status']}")

        if result["status"] == "PASS":

            details = result["details"]

            log(
                pprint.pformat(
                    details,
                    width=100
                )
            )

        else:
            log(f"Reason: {result['details']}")

    passed = sum(
        result["status"] == "PASS"
        for result in test_results
    )

    skipped = sum(
        result["status"] == "SKIPPED"
        for result in test_results
    )

    log("\n" + "=" * 65)
    log("DATASET VALIDATION SUMMARY")
    log("=" * 65)

    log(f"Recommended combinations: {len(recommendations)}")
    log(f"Statistical tests executed successfully: {passed}")
    log(f"Statistical tests skipped during execution: {skipped}")
    log(f"Selector-level skipped combinations: {len(skipped_recommendations)}")

    return lines, True


# --------------------------------------------------
# 8. MASTER VALIDATION
# --------------------------------------------------

def main():

    REPORT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(
        DATA_FOLDER.glob("*.csv")
    )

    if not files:
        print(f"No CSV files found in: {DATA_FOLDER}")
        return

    all_lines = []
    dataset_summary = []

    print(f"\nFound {len(files)} CSV datasets.")
    print("Starting complete analytics validation...\n")

    for file_path in files:

        lines, ingestion_passed = validate_dataset(file_path)

        all_lines.extend(lines)

        dataset_summary.append({
            "dataset": file_path.name,
            "ingestion": (
                "PASS" if ingestion_passed else "FAIL"
            )
        })

        print(
            f"{file_path.name}: "
            f"{'INGESTION PASS' if ingestion_passed else 'INGESTION FAIL'}"
        )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    all_lines.append("\n" + "=" * 75)
    all_lines.append("FINAL DATASET SUMMARY")
    all_lines.append("=" * 75)

    for item in dataset_summary:
        all_lines.append(
            f"{item['dataset']} | "
            f"Ingestion: {item['ingestion']}"
        )

    passed_datasets = sum(
        item["ingestion"] == "PASS"
        for item in dataset_summary
    )

    all_lines.append(
        f"\nTotal datasets found: {len(files)}"
    )

    all_lines.append(
        f"Ingestion passed: {passed_datasets}"
    )

    all_lines.append(
        f"Ingestion failed: {len(files) - passed_datasets}"
    )

    REPORT_FILE.write_text(
        "\n".join(all_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("COMPLETE ANALYTICS VALIDATION FINISHED")
    print("=" * 60)

    print(f"Datasets tested: {len(files)}")
    print(f"Ingestion passed: {passed_datasets}")
    print(f"Report saved to: {REPORT_FILE}")

    if passed_datasets == len(files):
        print("\nALL DATASETS PASSED INGESTION!")


if __name__ == "__main__":
    main()
