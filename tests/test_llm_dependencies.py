
from importlib.metadata import version, PackageNotFoundError


PACKAGES = [
    "openai",
    "langchain",
    "langchain-openai",
    "langchain-core",
    "langgraph",
    "python-dotenv",
    "pydantic",
]


def main():
    print("\n" + "=" * 60)
    print("LLM DEPENDENCY VALIDATION")
    print("=" * 60)

    passed = 0
    failed = 0

    for package in PACKAGES:
        try:
            package_version = version(package)
            print(f"{package}: PASS | Version: {package_version}")
            passed += 1

        except PackageNotFoundError:
            print(f"{package}: FAIL | Not installed")
            failed += 1

    print("-" * 60)
    print(f"Packages passed: {passed}/{len(PACKAGES)}")
    print(f"Packages failed: {failed}/{len(PACKAGES)}")

    if failed == 0:
        print("\nALL LLM DEPENDENCIES INSTALLED SUCCESSFULLY!")
    else:
        print("\nSOME DEPENDENCIES ARE MISSING.")

    print("=" * 60)


if __name__ == "__main__":
    main()
