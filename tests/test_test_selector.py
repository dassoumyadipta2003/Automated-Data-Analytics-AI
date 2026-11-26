
from pathlib import Path
import sys
import pprint

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset
from src.analytics.test_selector import select_statistical_tests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "sample"


def main():
    files = sorted(DATA_FOLDER.glob("*.csv"))

    for file_path in files:
        print("\n" + "=" * 65)
        print("DATASET:", file_path.name)
        print("=" * 65)

        df = load_dataset(str(file_path))
        result = select_statistical_tests(df)

        print("\nRECOMMENDED TESTS:")
        pprint.pprint(result["recommended_tests"], width=100)

        print("\nSKIPPED TESTS:")
        pprint.pprint(result["skipped_tests"], width=100)


if __name__ == "__main__":
    main()
