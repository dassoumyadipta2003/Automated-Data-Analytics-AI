
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALIDATION_SCRIPTS = [
    ("INGESTION + PROFILING + EDA + STATISTICS",
     "tests/test_all_datasets.py"),

    ("DATA CLEANING",
     "tests/test_all_cleaning.py"),

    ("DATA VISUALIZATION",
     "tests/test_all_visualisations.py"),
]


def main():
    print("\n" + "=" * 75)
    print("FINAL PROJECT VALIDATION")
    print("=" * 75)

    results = []

    for module_name, script_path in VALIDATION_SCRIPTS:
        print(f"\n\n{'=' * 75}")
        print(f"RUNNING: {module_name}")
        print("=" * 75)

        try:
            subprocess.run(
                [sys.executable, str(PROJECT_ROOT / script_path)],
                cwd=PROJECT_ROOT,
                check=True
            )

            results.append((module_name, "PASS"))

        except subprocess.CalledProcessError as error:
            print(f"\nFAILED: {module_name}")
            print(f"Exit code: {error.returncode}")
            results.append((module_name, "FAIL"))

        except Exception as error:
            print(f"\nERROR: {error}")
            results.append((module_name, "FAIL"))

    print("\n\n" + "=" * 75)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 75)

    for module_name, status in results:
        print(f"{module_name}: {status}")

    passed = sum(status == "PASS" for _, status in results)
    failed = len(results) - passed

    print("-" * 75)
    print(f"Validation modules passed: {passed}/{len(results)}")
    print(f"Validation modules failed: {failed}/{len(results)}")

    if failed == 0:
        print("\nALL FINAL VALIDATION MODULES PASSED!")
    else:
        print("\nSOME VALIDATION MODULES FAILED. CHECK THE OUTPUT ABOVE.")

    print("=" * 75)


if __name__ == "__main__":
    main()
