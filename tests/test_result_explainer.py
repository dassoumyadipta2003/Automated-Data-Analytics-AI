
from src.agents.schemas import (
    AnalyticsResponse,
    AnalysisFinding,
)

from src.agents.result_explainer import (
    prepare_execution_results,
    validate_explanation,
    generate_analysis_explanation,
)


# ---------------------------------------------------------
# MOCK STRUCTURED LLM
# ---------------------------------------------------------

class FakeStructuredLLM:
    def __init__(self, response):
        self.response = response
        self.selected_schema = None
        self.received_messages = None
        self.call_count = 0

    def with_structured_output(self, schema):
        self.selected_schema = schema
        return self

    def invoke(self, messages):
        self.call_count += 1
        self.received_messages = messages
        return self.response


# ---------------------------------------------------------
# SAMPLE EXECUTION REPORTS
# ---------------------------------------------------------

def create_success_report():
    return {
        "status": "success",
        "objective": "Measure the relationship between age and spending.",
        "total_steps": 1,
        "successful_steps": 1,
        "failed_steps": 0,
        "results": [
            {
                "tool_name": "correlation_test",
                "status": "success",
                "result": {
                    "column_x": "Age",
                    "column_y": "Total Spend",
                    "method": "pearson",
                    "correlation": 0.85,
                    "p_value": 0.001,
                },
                "error": None,
            }
        ],
    }


def create_partial_report():
    return {
        "status": "partial",
        "objective": "Explore customer data.",
        "total_steps": 2,
        "successful_steps": 1,
        "failed_steps": 1,
        "results": [
            {
                "tool_name": "profile_dataset",
                "status": "success",
                "result": {"rows": 1000, "columns": 5},
                "error": None,
            },
            {
                "tool_name": "generate_eda_report",
                "status": "failed",
                "result": None,
                "error": "Test analysis failure.",
            },
        ],
    }


def create_failed_report():
    return {
        "status": "failed",
        "objective": "Run statistical analysis.",
        "total_steps": 1,
        "successful_steps": 0,
        "failed_steps": 1,
        "results": [
            {
                "tool_name": "correlation_test",
                "status": "failed",
                "result": None,
                "error": "Invalid column.",
            }
        ],
    }


def create_success_response():
    return AnalyticsResponse(
        status="success",
        summary="A strong positive correlation was observed.",
        findings=[
            AnalysisFinding(
                finding="Age and total spending have a strong positive linear association.",
                evidence="Pearson correlation = 0.85; p-value = 0.001.",
            )
        ],
        limitations=[
            "Correlation does not establish causation."
        ],
        tools_used=["correlation_test"],
    )


# ---------------------------------------------------------
# EXECUTION RESULT PREPARATION
# ---------------------------------------------------------

def test_prepare_successful_results():
    context = prepare_execution_results(create_success_report())

    assert len(context["successful_results"]) == 1
    assert context["executed_tools"] == ["correlation_test"]
    assert context["execution_status"] == "success"


def test_prepare_partial_results():
    context = prepare_execution_results(create_partial_report())

    assert len(context["successful_results"]) == 1
    assert len(context["unsuccessful_operations"]) == 1
    assert context["executed_tools"] == ["profile_dataset"]


def test_prepare_failed_results():
    context = prepare_execution_results(create_failed_report())

    assert context["successful_results"] == []
    assert len(context["unsuccessful_operations"]) == 1
    assert context["executed_tools"] == []


def test_invalid_execution_report_rejected():
    try:
        prepare_execution_results("invalid")
    except TypeError:
        return

    raise AssertionError("Invalid execution report should be rejected.")


# ---------------------------------------------------------
# EXPLANATION VALIDATION
# ---------------------------------------------------------

def test_valid_explanation():
    response = create_success_response()
    context = prepare_execution_results(create_success_report())

    validated = validate_explanation(response, context)

    assert validated is response
    assert validated.status == "success"


def test_unexecuted_tool_claim_rejected():
    response = AnalyticsResponse(
        status="success",
        summary="Analysis completed.",
        tools_used=["correlation_test", "one_way_anova"],
    )

    context = prepare_execution_results(create_success_report())

    try:
        validate_explanation(response, context)
    except ValueError:
        return

    raise AssertionError("Unexecuted tools must not be reported.")


def test_failed_execution_cannot_be_success():
    response = AnalyticsResponse(
        status="success",
        summary="Analysis completed.",
        tools_used=[],
    )

    context = prepare_execution_results(create_failed_report())

    try:
        validate_explanation(response, context)
    except ValueError:
        return

    raise AssertionError("Failed execution cannot produce success status.")


def test_partial_execution_requires_partial_response():
    response = AnalyticsResponse(
        status="success",
        summary="Analysis completed.",
        tools_used=["profile_dataset"],
    )

    context = prepare_execution_results(create_partial_report())

    try:
        validate_explanation(response, context)
    except ValueError:
        return

    raise AssertionError("Partial execution requires partial status.")


def test_failed_execution_requires_failed_response():
    response = AnalyticsResponse(
        status="partial",
        summary="Some analysis completed.",
        tools_used=[],
    )

    context = prepare_execution_results(create_failed_report())

    try:
        validate_explanation(response, context)
    except ValueError:
        return

    raise AssertionError("Failed execution requires failed status.")


# ---------------------------------------------------------
# LLM EXPLANATION GENERATION
# ---------------------------------------------------------

def test_generate_successful_explanation():
    llm = FakeStructuredLLM(create_success_response())

    result = generate_analysis_explanation(
        llm,
        create_success_report(),
    )

    assert isinstance(result, AnalyticsResponse)
    assert result.status == "success"
    assert result.tools_used == ["correlation_test"]
    assert llm.call_count == 1


def test_failed_execution_skips_llm():
    llm = FakeStructuredLLM(None)

    result = generate_analysis_explanation(
        llm,
        create_failed_report(),
    )

    assert result.status == "failed"
    assert result.tools_used == []
    assert llm.call_count == 0


def test_llm_receives_actual_computation_results():
    llm = FakeStructuredLLM(create_success_response())

    generate_analysis_explanation(
        llm,
        create_success_report(),
    )

    content = "\n".join(
        str(message.content)
        for message in llm.received_messages
    )

    assert "0.85" in content
    assert "0.001" in content
    assert "correlation_test" in content


def test_structured_response_schema_used():
    llm = FakeStructuredLLM(create_success_response())

    generate_analysis_explanation(
        llm,
        create_success_report(),
    )

    assert llm.selected_schema is AnalyticsResponse


def test_partial_explanation():
    response = AnalyticsResponse(
        status="partial",
        summary="Dataset profiling completed, but EDA failed.",
        findings=[
            AnalysisFinding(
                finding="The dataset contains 1000 rows and 5 columns.",
                evidence="Profiling result: rows=1000, columns=5.",
            )
        ],
        limitations=[
            "EDA could not be completed."
        ],
        tools_used=["profile_dataset"],
    )

    llm = FakeStructuredLLM(response)

    result = generate_analysis_explanation(
        llm,
        create_partial_report(),
    )

    assert result.status == "partial"
    assert result.tools_used == ["profile_dataset"]


def test_missing_llm_rejected():
    try:
        generate_analysis_explanation(
            None,
            create_success_report(),
        )
    except ValueError:
        return

    raise AssertionError("A missing LLM should be rejected.")


# ---------------------------------------------------------
# RUN ALL TESTS
# ---------------------------------------------------------

if __name__ == "__main__":
    test_functions = [
        value
        for name, value in globals().copy().items()
        if name.startswith("test_") and callable(value)
    ]

    passed = 0
    failed = 0

    for test in test_functions:
        try:
            test()
            print(f"PASS: {test.__name__}")
            passed += 1
        except Exception as error:
            print(f"FAIL: {test.__name__}: {error}")
            failed += 1

    print("\n========== RESULT EXPLAINER TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
