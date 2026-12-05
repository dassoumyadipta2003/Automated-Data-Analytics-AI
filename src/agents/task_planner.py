
import json
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from src.agents.schemas import AnalyticsPlan
from src.agents.structured_output import (
    create_structured_planner,
    parse_analytics_plan,
)
from src.agents.tool_safety import validate_tool_arguments



SYSTEM_PROMPT = """
You are the analytical task planner for an AI-powered data analytics agent.

Your job is to convert a user's natural-language question into a
structured analytical plan.

STRICT RULES:

1.Select tools only from the supplied available tools.
2.Use exact column names from the supplied dataset profile.
3.Never invent dataset columns, values, statistics or results.
4.Choose tools based on the user's actual analytical objective.
5.Use statistical tests only when the available dataset information
   supports the required variable types.
6.Use profiling or EDA when the question requires initial exploration.
7.Break complex questions into ordered analytical steps.
8.Keep the plan relevant. Do not add unnecessary operations.
9.Do not claim that any analysis has already been executed.
10.Do not generate Python code, SQL queries or shell commands.

TOOL SELECTION RULES:

11.For questions about row-level missingness, whether missing values are
    concentrated in the same rows, complete rows, or rows remaining after
    dropping incomplete records, use missingness_summary. It reports actual
    nulls using dropna semantics and recognized placeholder tokens separately.
    Do not infer row overlap from per-column missing-value counts.

12.For questions asking for the highest, lowest, top N or bottom N
    records, use top_n_records.

13.For top_n_records:
    - identifier_column must be an actual identifier or record
      identification column from the dataset profile.
    - value_column must be an actual numeric column.
    - top_n must be an integer between 1 and 100.
    - Use 10 when the user asks for a top or bottom list without
      specifying a number.

14.For ordinary correlation questions between two numeric variables,
    use correlation_test with two distinct numeric columns.

15.For questions asking which numerical variables are most strongly
    correlated with a binary outcome or target (for example Churn,
    Default, Converted, Yes/No or 0/1), use target_correlation.
    - target_column must be the actual binary outcome column.
    - predictor_columns may contain numerical predictor columns only.
    - Exclude identifier columns such as CustomerID.
    - Do not use Welch's t-test, Mann-Whitney, or ordinary pairwise
      correlation_test as a substitute for this target-ranking task.
    - The tool returns point-biserial correlations ranked by absolute
      correlation strength, with p-values and sample sizes.
    - Describe results as associations, not causal effects.
    - If the target is not clearly binary or its meaning is ambiguous,
      ask for clarification rather than guessing.

16.For grouped binary-outcome rate questions (for example churn rate
    by Subscription Type or Contract Length), use group_aggregate with
    aggregation="binary_rate", value_column set to the binary target,
    and group_by_column set to the requested category.
    - Use binary_rate instead of mean when the user requests rates,
      percentages, total counts, or positive-outcome counts.
    - The tool returns total group rows, rows with a known target,
      positive-class count, and positive-class rate percentage.
    - For numeric 0/1 targets, the positive class is 1. For recognizable
      Yes/No or True/False labels, infer the positive label. If the
      positive class is ambiguous, ask for clarification or pass an
      explicitly confirmed positive_value.
    - Use separate group_aggregate calls for each requested grouping
      column, keeping the same target and positive class.
    - Do not confuse aggregation by group with ranking individual records
      using top_n_records.

17.For ordinary group aggregation questions (for example sum/average
    by product or category), use group_aggregate when available.

    - Use group_aggregate ONLY when the user explicitly requests
      aggregation by a grouping column, such as by Item, by Category,
      for each product, or across customer segments.
    - Always provide group_by_column with an actual dataset column.
    - Never use group_aggregate for an overall dataset-wide mean,
      median, standard deviation, sum, minimum or maximum.
    - For overall descriptive statistics without grouping, use
      generate_eda_report.
    - If a question requests both overall descriptive statistics
      and grouped aggregation, create separate steps for each operation.
    - For Top-N grouped categories, use group_aggregate.
      For Top-N individual dataset records, use top_n_records.


18.For requests to create, draw, plot or visualize an aggregated numeric
    measure by category/group (for example a bar chart of total Amount by
    Category), use grouped_aggregation_bar_chart.
    - Set group_by_column to the requested categorical/binary column.
    - Set value_column to the requested numeric measure.
    - Choose aggregation from the wording: sum/total -> "sum"; average/mean
      -> "mean"; median -> "median"; count/frequency -> "count".
    - Use top_n=100 by default so all categories are included, and
      ascending=false for highest aggregate first unless the user asks
      for ascending/lowest first.
    - Do not substitute categorical_distribution_chart: that tool plots
      category frequencies, not an aggregated numeric measure.
    - Do not use group_aggregate alone when the user explicitly asks for
      a chart; the grouped_aggregation_bar_chart tool creates the chart.
    - If the user also requests a written table of aggregates, add a
      separate group_aggregate step.

19.For Chi-square questions, use chi_square_test only with
    two distinct categorical or binary columns.

20.For group comparison tests, use the appropriate numeric
    measurement column and a valid grouping column.

21.Never use the same column as both variables in a two-variable test.

22.If the user asks about a concept such as customer satisfaction,
    salary or income, first check whether a corresponding column
    actually exists in the dataset profile.

23.Never assume that a different column is a valid proxy for a
    requested concept. For example, Total Spend is not salary,
    and churn is not customer satisfaction.

24.If the requested concept or a necessary variable is absent:
    - Set status to "needs_clarification".
    - Return an empty steps list.
    - Explain which requested information or column is unavailable.
    - Explain that the requested analysis cannot be performed
      reliably with the available dataset.
    - Do not select any analytical tool.
    - Do not invent a substitute variable.
    - Do not attempt an unrelated statistical test.

25.Set status to "ready" only when at least one valid analytical
    operation can be performed using available dataset columns.

26.When status is "ready", provide one or more valid analytical
    steps. Never return an empty steps list with status "ready".

27.When status is "needs_clarification", return no executable
    steps. Never include tools in a clarification plan.

The output must follow the supplied AnalyticsPlan schema,
including its status, objective, steps and explanation fields.

Remember:
You are planning analysis, not performing calculations.
Actual calculations will be executed separately by approved Python tools.
"""


def _serialize_context(data: Any) -> str:
    """Convert context data into readable JSON."""
    return json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


def build_planner_context(
    dataset_profile: dict,
    tools: list,
    retrieved_context: str = "",
) -> dict:
    """
    Prepare dataset information and available tool descriptions
    for the analytical planner.
    """
    if not isinstance(dataset_profile, dict):
        raise TypeError("Dataset profile must be a dictionary.")

    if not tools:
        raise ValueError("At least one analytics tool is required.")

    tool_descriptions = []
    seen_names = set()

    for tool in tools:
        if not hasattr(tool, "name") or not hasattr(tool, "description"):
            raise TypeError("Every tool must have a name and description.")

        if tool.name in seen_names:
            raise ValueError(f"Duplicate tool name: {tool.name}")

        seen_names.add(tool.name)

        input_schema = tool.get_input_schema()

        tool_descriptions.append({
            "name": tool.name,
            "description": tool.description,
            "arguments_schema": input_schema.model_json_schema(),
        })

    return {
        "dataset_profile": dataset_profile,
        "available_tools": tool_descriptions,
        "retrieved_context": retrieved_context,
    }


def _get_available_columns(dataset_profile: dict) -> set[str]:
    """
    Extract actual column names from the dataset profile.
    """
    available_columns = set()

    for key in (
        "numeric_columns",
        "categorical_columns",
        "binary_columns",
        "datetime_columns",
        "identifier_columns",
    ):
        values = dataset_profile.get(key, [])

        if isinstance(values, list):
            available_columns.update(
                str(column) for column in values
            )

    # Also include columns represented in the profile's statistics.
    column_statistics = dataset_profile.get("column_statistics", {})

    if isinstance(column_statistics, dict):
        available_columns.update(
            str(column) for column in column_statistics.keys()
        )

    # Missing-value metadata contains actual dataset column names too.
    missing_values = dataset_profile.get("missing_values", {})

    if isinstance(missing_values, dict):
        available_columns.update(
            str(column) for column in missing_values.keys()
        )

    return available_columns


def _validate_dataset_columns(
    request,
    dataset_profile: dict,
    step_number: int,
) -> None:
    """
    Validate planned column arguments against the dataset profile.
    """

    available_columns = _get_available_columns(dataset_profile)
    arguments = request.arguments

    column_arguments = (
        "column",
        "column_x",
        "column_y",
        "value_column",
        "group_column",
        "group_by_column",
        "column_a",
        "column_b",
        "identifier_column",
        "date_column",
        "target_column",
    )

    for argument_name in column_arguments:
        column_name = arguments.get(argument_name)

        if column_name is None:
            continue

        if not isinstance(column_name, str):
            raise ValueError(
                f"Step {step_number}: '{argument_name}' must be "
                "a single column name."
            )

        if column_name not in available_columns:
            raise ValueError(
                f"Step {step_number}: column '{column_name}' "
                "does not exist in the dataset profile. "
                f"Available columns: {sorted(available_columns)}"
            )

    # Validate list-valued column arguments used by target_correlation.
    for argument_name in ("predictor_columns", "exclude_columns"):
        column_names = arguments.get(argument_name)
        if column_names is None:
            continue
        if not isinstance(column_names, list):
            raise ValueError(
                f"Step {step_number}: '{argument_name}' must be a list "
                "of column names."
            )
        for column_name in column_names:
            if not isinstance(column_name, str):
                raise ValueError(
                    f"Step {step_number}: every item in '{argument_name}' "
                    "must be a column name."
                )
            if column_name not in available_columns:
                raise ValueError(
                    f"Step {step_number}: column '{column_name}' in "
                    f"'{argument_name}' does not exist in the dataset profile. "
                    f"Available columns: {sorted(available_columns)}"
                )

    if request.tool_name == "target_correlation":
        target_column = arguments.get("target_column")
        predictor_columns = arguments.get("predictor_columns") or []
        if target_column and target_column in predictor_columns:
            raise ValueError(
                f"Step {step_number}: target_column cannot also appear "
                "in predictor_columns."
            )

    # Prevent accidentally testing a column against itself.
    two_column_tools = {
        "correlation_test": ("column_x", "column_y"),
        "chi_square_test": ("column_a", "column_b"),
        "welch_t_test": ("value_column", "group_column"),
        "mann_whitney_test": ("value_column", "group_column"),
        "one_way_anova": ("value_column", "group_column"),
        "kruskal_wallis_test": ("value_column", "group_column"),
    }

    if request.tool_name in two_column_tools:
        first_name, second_name = two_column_tools[request.tool_name]

        first_column = arguments.get(first_name)
        second_column = arguments.get(second_name)

        if (
            first_column is not None
            and second_column is not None
            and first_column == second_column
        ):
            raise ValueError(
                f"Step {step_number}: '{request.tool_name}' "
                "requires two different columns, but both arguments "
                f"refer to '{first_column}'."
            )


def validate_analytics_plan(
    plan: AnalyticsPlan,
    tools: list,
    dataset_profile: dict | None = None,
) -> AnalyticsPlan:
    """
    Verify that every planned tool exists, its arguments match
    the registered tool schema, and its columns exist in the dataset.
    """

    registry = {tool.name: tool for tool in tools}

    if not registry:
        raise ValueError("No analytics tools are available.")

    for step_number, request in enumerate(plan.steps, start=1):

        if request.tool_name not in registry:
            raise ValueError(
                f"Step {step_number}: tool '{request.tool_name}' "
                "is not registered."
            )

        try:
            validate_tool_arguments(
                registry[request.tool_name],
                request.arguments,
            )
        except Exception as error:
            raise ValueError(
                f"Step {step_number}: invalid arguments for "
                f"'{request.tool_name}': {error}"
            ) from error

        if dataset_profile is not None:
            _validate_dataset_columns(
                request=request,
                dataset_profile=dataset_profile,
                step_number=step_number,
            )

    return plan


def convert_question_to_plan(
    llm: Any,
    question: str,
    dataset_profile: dict,
    tools: list,
    retrieved_context: str = "",
) -> AnalyticsPlan:
    """
    Convert a natural-language analytics question into a
    validated multi-step AnalyticsPlan.

    The LLM only creates the plan. It does not execute tools
    or calculate statistical results.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("User question cannot be empty.")

    context = build_planner_context(
        dataset_profile=dataset_profile,
        tools=tools,
        retrieved_context=retrieved_context,
    )

    structured_llm = create_structured_planner(llm)

    user_message = f"""
USER QUESTION:
{question}

DATASET PROFILE:
{_serialize_context(context["dataset_profile"])}

AVAILABLE ANALYTICS TOOLS:
{_serialize_context(context["available_tools"])}

RETRIEVED REFERENCE CONTEXT:
{context["retrieved_context"] or "No additional reference context provided."}

Create an analytical plan for the user's question.

For row-level missingness, complete-row counts, or dropna impact questions,
select missingness_summary. Do not use only detect_missing_values or
 generate_cleaning_report to infer how missing cells overlap across rows.

Use exact column names from the dataset profile.
Select only tools from the available tools list.
Provide the required arguments for every selected tool.
Do not report results because no tools have been executed yet.

For overall descriptive statistics without grouping, use
generate_eda_report.

For aggregation by a category or grouping column, use
group_aggregate and always provide group_by_column.

For a chart of an aggregated numeric measure by category, use
grouped_aggregation_bar_chart. Set group_by_column, value_column,
aggregation, top_n=100 (unless the user specifies another limit), and
ascending=false for descending/highest-first order. Do not substitute
categorical_distribution_chart because it plots frequencies, not sums
or averages. If both a chart and a written aggregate table are requested,
use both grouped_aggregation_bar_chart and group_aggregate.

Never select group_aggregate for an overall statistic without grouping.

For Top-N individual records, use top_n_records.
For Top-N grouped categories, use group_aggregate.

If the question requests both overall statistics and grouped
aggregation, create separate analytical steps for both.

For a request to rank numerical predictors by their relationship with
 a binary target such as Churn, use target_correlation (not Welch's t-test).
Use exact target and predictor column names from the profile, and exclude
identifier columns. For ordinary correlation between two numeric columns,
continue to use correlation_test.

If a requested concept or necessary variable is absent:
- Set status to "needs_clarification".
- Set steps to an empty list.
- Explain the missing information in the explanation field.
- Do not select or execute any tool.
- Do not substitute another column.

If the requested analysis is supported by the dataset:
- Set status to "ready".
- Include the required valid analytical steps.

Never use the same column twice in a two-variable statistical test.
"""

    response = structured_llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    plan = parse_analytics_plan(response)

    return validate_analytics_plan(
        plan=plan,
        tools=tools,
        dataset_profile=dataset_profile,
    )
