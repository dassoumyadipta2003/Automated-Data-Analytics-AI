import numpy as np
import pandas as pd
import pytest

from src.analytics.statistics import target_correlation


def test_target_correlation_ranks_numeric_predictors_by_absolute_strength():
    df = pd.DataFrame({
        "strong": [0, 0, 0, 1, 1, 1],
        "weak": [0, 1, 0, 1, 0, 1],
        "Churn": [0, 0, 0, 1, 1, 1],
    })

    result = target_correlation(df, "Churn")

    assert result["method"] == "point-biserial"
    assert result["results"][0]["predictor"] == "strong"
    assert result["results"][0]["correlation"] == pytest.approx(1.0)
    assert result["results"][0]["sample_size"] == 6
    assert result["target_encoding"] == {"0": "0", "1": "1"}


def test_target_correlation_supports_string_binary_target():
    df = pd.DataFrame({
        "score": [1, 2, 3, 8, 9, 10],
        "Outcome": ["No", "No", "No", "Yes", "Yes", "Yes"],
    })

    result = target_correlation(df, "Outcome")

    assert result["results"][0]["correlation"] > 0
    assert result["target_encoding"] == {"0": "No", "1": "Yes"}


def test_target_correlation_excludes_identifiers_when_requested():
    df = pd.DataFrame({
        "CustomerID": [1, 2, 3, 4, 5, 6],
        "metric": [2, 1, 3, 4, 6, 5],
        "Churn": [0, 0, 0, 1, 1, 1],
    })

    result = target_correlation(
        df, "Churn", exclude_columns=["CustomerID"]
    )

    assert [row["predictor"] for row in result["results"]] == ["metric"]


def test_target_correlation_skips_constant_and_missing_predictors():
    df = pd.DataFrame({
        "constant": [1, 1, 1, 1, 1, 1],
        "usable": [1, 2, 3, 4, 5, 6],
        "Churn": [0, 0, 0, 1, 1, 1],
    })

    result = target_correlation(df, "Churn")

    assert [row["predictor"] for row in result["results"]] == ["usable"]
    assert result["skipped_predictors"][0]["column"] == "constant"


def test_target_correlation_requires_exactly_two_target_classes():
    df = pd.DataFrame({
        "metric": [1, 2, 3, 4, 5, 6],
        "target": [0, 0, 1, 1, 2, 2],
    })

    with pytest.raises(ValueError, match="exactly 2 observed classes"):
        target_correlation(df, "target")


def test_target_correlation_rejects_missing_target_column():
    df = pd.DataFrame({"metric": [1, 2, 3]})

    with pytest.raises(ValueError, match="does not exist"):
        target_correlation(df, "Churn")
