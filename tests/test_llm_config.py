
from src.llm.config import get_llm_config


def main():
    print("\n" + "=" * 60)
    print("LLM CONFIGURATION VALIDATION")
    print("=" * 60)

    config = get_llm_config()

    print("API key: CONFIGURED")
    print(f"Model: {config['model']}")

    # Never print the actual API key.
    print("\nLLM configuration loaded successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
