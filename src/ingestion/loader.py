
from pathlib import Path
import pandas as pd


SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".parquet"}


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load a CSV, Excel, or Parquet dataset.
    The original source file is never modified.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: {path.suffix}"
        )

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)

    elif path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)

    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    return df
