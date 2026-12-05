"""Explicit preview-and-approval workflow for targeted missing-value imputation."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd


def parse_imputation_request(question: str, columns: list[str]) -> dict | None:
    """Recognize a narrow, explicit single-column imputation request."""
    if not isinstance(question, str):
        return None

    text = question.strip()
    if not re.search(r"\b(imput(e|ation)|fill|replace|clean)\b", text, re.I):
        return None
    if not re.search(r"\b(missing|null|empty)\b", text, re.I):
        return None

    method_match = re.search(r"\b(mode|median|mean)\b", text, re.I)
    if not method_match:
        return None
    method = method_match.group(1).lower()

    # Match an exact dataset column name; do not let the model invent one.
    candidates = sorted((str(c) for c in columns), key=len, reverse=True)
    matched = None
    for column in candidates:
        pattern = rf"(?<!\w){re.escape(column)}(?!\w)"
        if re.search(pattern, text, re.I):
            matched = column
            break
    if matched is None:
        return None

    # Require explicit column-oriented language to avoid accidental interception.
    if not re.search(r"\b(column|feature|field)\b", text, re.I):
        return None

    return {"column": matched, "method": method}


def preview_imputation(df: pd.DataFrame, column: str, method: str) -> dict:
    """Return a read-only preview for actual nulls in one column."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")
    if method not in {"mode", "median", "mean"}:
        raise ValueError("Method must be mode, median, or mean.")

    series = df[column]
    missing_count = int(series.isna().sum())
    if missing_count == 0:
        raise ValueError(f"Column '{column}' has no actual missing values.")

    if method == "mode":
        modes = series.dropna().mode()
        if modes.empty:
            raise ValueError(f"Cannot determine a mode for '{column}'.")
        fill_value: Any = modes.iloc[0]
    else:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() == 0:
            raise ValueError(f"'{method}' imputation requires numeric values.")
        fill_value = float(numeric.median() if method == "median" else numeric.mean())
        if pd.api.types.is_integer_dtype(series.dtype) and float(fill_value).is_integer():
            fill_value = int(fill_value)

    return {
        "column": column,
        "method": method,
        "fill_value": fill_value.item() if hasattr(fill_value, "item") else fill_value,
        "cells_to_fill": missing_count,
        "missing_before": missing_count,
        "missing_after": 0,
        "scope": "actual null values in the selected column only",
    }


def apply_approved_imputation(
    df: pd.DataFrame, approved_preview: dict
) -> tuple[pd.DataFrame, dict]:
    """Apply exactly the operation described by a previously approved preview."""
    current = preview_imputation(
        df,
        approved_preview["column"],
        approved_preview["method"],
    )
    for key in ("column", "method", "fill_value", "cells_to_fill"):
        if current[key] != approved_preview[key]:
            raise ValueError(
                "The dataset changed after preview. Please generate a new preview."
            )

    cleaned = df.copy(deep=True)
    cleaned[approved_preview["column"]] = cleaned[
        approved_preview["column"]
    ].fillna(approved_preview["fill_value"])

    report = {
        **approved_preview,
        "status": "success",
        "cells_filled": int(approved_preview["cells_to_fill"]),
        "remaining_missing_in_column": int(
            cleaned[approved_preview["column"]].isna().sum()
        ),
        "original_dataset_preserved": True,
    }
    return cleaned, report
