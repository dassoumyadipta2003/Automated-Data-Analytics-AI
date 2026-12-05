import pandas as pd

from src.analytics.statistics import independent_t_test


def test_independent_t_test_returns_each_group_sample_size():
    df = pd.DataFrame({
        "totChol": [200, 210, 220, 230, 240, 250],
        "Heart_ stroke": ["yes", "yes", "No", "No", "No", "No"],
    })

    result = independent_t_test(
        df=df,
        value_column="totChol",
        group_column="Heart_ stroke",
        group_a="yes",
        group_b="No",
    )

    assert result["sample_size"] == 6
    assert result["group_a_sample_size"] == 2
    assert result["group_b_sample_size"] == 4
    assert result["group_a_mean"] == 205.0
    assert result["group_b_mean"] == 235.0
