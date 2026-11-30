
import json

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from src.agents.tool_calling import (
    bind_analytics_tools,
    run_tool_calling,
)


# ---------------------------------------------------------
# MOCK TOOL
# ---------------------------------------------------------

def calculate_average(column: str) -> dict:
    """Return a mock average for testing tool execution."""
    return {
        "column": column,
        "mean": 42.5,
    }


average_tool = StructuredTool.from_function(
    func=calculate_average,
    name="calculate_average",
    description="Calculate the average of a numeric column.",
)


# ---------------------------------------------------------
# FAKE LLM
# ---------------------------------------------------------

class FakeLLM:
    """Simulate an LLM that can request tools and return answers."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.received_messages = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.received_messages.append(messages)

        if not self.responses:
            raise RuntimeError("No mock LLM responses remaining.")

        return self.responses.pop(0)


# ---------------------------------------------------------
# TESTS
# ---------------------------------------------------------

def test_bind_tools():
    llm = FakeLLM([])

    bound_llm = bind_analytics_tools(
        llm,
        [average_tool],
    )

    assert bound_llm is llm
    assert len(llm.bound_tools) == 1
    assert llm.bound_tools[0].name == "calculate_average"


def test_tool_call_execution():
    llm = FakeLLM([
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate_average",
                    "args": {"column": "Revenue"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(
            content="The average revenue is 42.5.",
        ),
    ])

    result = run_tool_calling(
        llm,
        [average_tool],
        "Calculate the average revenue.",
    )

    assert result["status"] == "success"
    assert result["final_response"] == (
        "The average revenue is 42.5."
    )
    assert len(result["executed_tools"]) == 1
    assert result["executed_tools"][0]["status"] == "success"


def test_tool_result_is_returned_to_llm():
    llm = FakeLLM([
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate_average",
                    "args": {"column": "Revenue"},
                    "id": "call_2",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="Analysis completed."),
    ])

    run_tool_calling(
        llm,
        [average_tool],
        "Find average revenue.",
    )

    second_request = llm.received_messages[1]

    tool_messages = [
        message
        for message in second_request
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    result = json.loads(tool_messages[0].content)

    assert result["column"] == "Revenue"
    assert result["mean"] == 42.5


def test_no_tool_call():
    llm = FakeLLM([
        AIMessage(content="Hello! How can I help?")
    ])

    result = run_tool_calling(
        llm,
        [average_tool],
        "Hello.",
    )

    assert result["status"] == "success"
    assert result["final_response"] == "Hello! How can I help?"
    assert result["executed_tools"] == []


def test_tool_execution_error():
    def failing_tool(column: str) -> dict:
        raise ValueError("Invalid column.")

    tool = StructuredTool.from_function(
        func=failing_tool,
        name="failing_tool",
        description="A tool that intentionally fails.",
    )

    llm = FakeLLM([
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "failing_tool",
                    "args": {"column": "Invalid"},
                    "id": "call_3",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="The requested analysis failed."),
    ])

    result = run_tool_calling(
        llm,
        [tool],
        "Run the analysis.",
    )

    assert result["status"] == "success"
    assert result["executed_tools"][0]["status"] == "failed"
    assert "Invalid column" in result["executed_tools"][0]["error"]


def test_unknown_tool_is_rejected():
    llm = FakeLLM([
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "unknown_tool",
                    "args": {},
                    "id": "call_4",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content="The requested tool is unavailable."),
    ])

    result = run_tool_calling(
        llm,
        [average_tool],
        "Run an unknown operation.",
    )

    assert result["status"] == "success"
    assert result["executed_tools"][0]["status"] == "rejected"


def test_max_iterations():
    llm = FakeLLM([
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate_average",
                    "args": {"column": "Revenue"},
                    "id": "call_5",
                    "type": "tool_call",
                }
            ],
        ),
    ])

    result = run_tool_calling(
        llm,
        [average_tool],
        "Calculate average.",
        max_iterations=1,
    )

    assert result["status"] == "max_iterations_reached"


def test_invalid_question():
    llm = FakeLLM([])

    try:
        run_tool_calling(
            llm,
            [average_tool],
            "",
        )
    except ValueError:
        return

    raise AssertionError("Empty question should raise ValueError.")


def test_empty_tool_list():
    llm = FakeLLM([])

    try:
        bind_analytics_tools(llm, [])
    except ValueError:
        return

    raise AssertionError("Empty tool list should raise ValueError.")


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

    print("\n========== TOOL CALLING TEST SUMMARY ==========")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if failed:
        raise SystemExit(1)
