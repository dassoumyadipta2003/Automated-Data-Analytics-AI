
from pathlib import Path
import sys
import pprint

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.ingestion.loader import load_dataset

from src.analytics.statistics import (
    correlation_test,
    independent_t_test,
    mann_whitney_test,
    chi_square_test,
    one_way_anova,
    kruskal_wallis_test,
)


if __name__ == "__main__":

    file_path = input("Enter dataset path: ").strip().strip('"')

    df = load_dataset(file_path)

    print("\nDATASET:", df.shape)

    print("\n========== PEARSON CORRELATION ==========")
    pprint.pp(
        correlation_test(df, "Support Calls", "Age")
    )

    print("\n========== SPEARMAN CORRELATION ==========")
    pprint.pp(
        correlation_test(
            df, "Support Calls", "Age", method="spearman"
        )
    )

    print("\n========== WELCH T-TEST ==========")
    pprint.pp(
        independent_t_test(
            df, "Total Spend", "Churn", 0, 1
        )
    )

    print("\n========== MANN-WHITNEY U ==========")
    pprint.pp(
        mann_whitney_test(
            df, "Total Spend", "Churn", 0, 1
        )
    )

    print("\n========== CHI-SQUARE TEST ==========")
    pprint.pp(
        chi_square_test(df, "Gender", "Churn")
    )

    print("\n========== ONE-WAY ANOVA ==========")
    pprint.pp(
        one_way_anova(
            df, "Total Spend", "Subscription Type"
        )
    )

    print("\n========== KRUSKAL-WALLIS ==========")
    pprint.pp(
        kruskal_wallis_test(
            df, "Total Spend", "Subscription Type"
        )
    )

    print("\nSTATISTICAL ANALYSIS COMPLETED!")
