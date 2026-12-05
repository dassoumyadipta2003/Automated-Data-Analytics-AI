import pandas as pd
import pytest

from src.analytics.cleaning_approval import (
    parse_imputation_request,
    preview_imputation,
    apply_approved_imputation,
)


def test_parse_explicit_item_mode_request():
    request = parse_imputation_request(
        "Clean the missing values in the Item column by replacing them with the mode.",
        ["Item", "Quantity"],
    )
    assert request == {"column": "Item", "method": "mode"}


def test_parse_requires_explicit_column_and_method():
    assert parse_imputation_request(
        "Clean missing values using a suitable method.",
        ["Item"],
    ) is None


def test_preview_is_read_only_and_counts_only_actual_nulls():
    df = pd.DataFrame({"Item": ["Juice", None, "Juice", "ERROR", None]})
    preview = preview_imputation(df, "Item", "mode")

    assert preview["fill_value"] == "Juice"
    assert preview["cells_to_fill"] == 2
    assert preview["scope"] == "actual null values in the selected column only"
    assert df["Item"].isna().sum() == 2
    assert df.loc[3, "Item"] == "ERROR"


def test_apply_changes_only_selected_column_and_actual_nulls():
    df = pd.DataFrame({
        "Item": ["Juice", None, "Juice", "ERROR"],
        "Quantity": [1, None, 3, 4],
    })
    preview = preview_imputation(df, "Item", "mode")

    cleaned, report = apply_approved_imputation(df, preview)

    assert cleaned["Item"].isna().sum() == 0
    assert cleaned.loc[3, "Item"] == "ERROR"
    assert cleaned["Quantity"].isna().sum() == 1
    assert df["Item"].isna().sum() == 1
    assert report["cells_filled"] == 1
    assert report["original_dataset_preserved"] is True


def test_approval_preview_is_invalidated_if_data_changes():
    df = pd.DataFrame({"Item": ["Juice", None, "Juice"]})
    preview = preview_imputation(df, "Item", "mode")
    changed = df.copy()
    changed.loc[0, "Item"] = "Coffee"

    with pytest.raises(ValueError, match="dataset changed"):
        apply_approved_imputation(changed, preview)


def test_numeric_median_preview_and_apply():
    df = pd.DataFrame({"Quantity": [1, None, 3]})
    preview = preview_imputation(df, "Quantity", "median")
    cleaned, report = apply_approved_imputation(df, preview)

    assert preview["fill_value"] == 2
    assert cleaned["Quantity"].tolist() == [1.0, 2.0, 3.0]
    assert report["remaining_missing_in_column"] == 0


def test_rejects_non_numeric_mean():
    df = pd.DataFrame({"Item": ["Juice", None, "Coffee"]})
    with pytest.raises(ValueError, match="requires numeric"):
        preview_imputation(df, "Item", "mean")
