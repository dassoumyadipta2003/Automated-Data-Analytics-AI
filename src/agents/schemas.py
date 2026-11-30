
from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator


AnalyticsToolName = Literal[
    "profile_dataset",
    "generate_eda_report",
    "select_statistical_tests",
    "correlation_test",
    "welch_t_test",
    "mann_whitney_test",
    "chi_square_test",
    "one_way_anova",
    "kruskal_wallis_test",
    "detect_missing_values",
    "normalize_missing_values",
    "impute_missing_values",
    "handle_outliers",
    "generate_cleaning_report",
    "numerical_distribution_chart",
    "categorical_distribution_chart",
    "correlation_heatmap",
    "time_series_plot",
]


class AnalyticsToolRequest(BaseModel):
    """Structured request for selecting one approved analytics tool."""

    model_config = ConfigDict(extra="forbid")

    tool_name: AnalyticsToolName = Field(
        description="Name of the approved analytics tool to execute."
    )

    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments required by the selected analytics tool."
    )

    reasoning: str = Field(
        min_length=1,
        description="Brief explanation for selecting this tool."
    )

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Tool arguments must be a dictionary.")
        return value


class AnalyticsPlan(BaseModel):
    """Structured analytical plan for a user's question."""

    model_config = ConfigDict(extra="forbid")

    objective: str = Field(
        min_length=1,
        description="What the user wants to understand or accomplish."
    )

    steps: list[AnalyticsToolRequest] = Field(
        min_length=1,
        description="Ordered list of approved analytics tool requests."
    )

    explanation: str = Field(
        min_length=1,
        description="Brief explanation of the proposed analytical approach."
    )


class AnalysisFinding(BaseModel):
    """One finding from an executed analytical operation."""

    model_config = ConfigDict(extra="forbid")

    finding: str = Field(
        min_length=1,
        description="A factual finding grounded in the executed analysis."
    )

    evidence: str = Field(
        min_length=1,
        description="Numerical result or output supporting this finding."
    )


class AnalyticsResponse(BaseModel):
    """Structured final response returned to the user."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success", "partial", "failed"] = Field(
        description="Overall status of the requested analysis."
    )

    summary: str = Field(
        min_length=1,
        description="Concise summary of the analysis."
    )

    findings: list[AnalysisFinding] = Field(
        default_factory=list,
        description="Key findings supported by executed analysis results."
    )

    limitations: list[str] = Field(
        default_factory=list,
        description="Limitations, missing data or caveats."
    )

    tools_used: list[str] = Field(
        default_factory=list,
        description="Names of analytics tools actually executed."
    )
