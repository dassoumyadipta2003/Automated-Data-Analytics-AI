
from typing import Any


# These tools change the in-memory working dataset.
# They must receive explicit approval before execution.
MUTATING_TOOL_NAMES = {
    "normalize_missing_values",
    "impute_missing_values",
    "handle_outliers",
}

MAX_ARGUMENTS = 30
MAX_STRING_LENGTH = 10_000
MAX_NESTING_DEPTH = 5


def _validate_value(value: Any, depth: int = 0) -> None:
    """Check argument values for excessive size or nesting."""

    if depth > MAX_NESTING_DEPTH:
        raise ValueError("Tool arguments exceed maximum nesting depth.")

    if isinstance(value, str):
        if len(value) > MAX_STRING_LENGTH:
            raise ValueError("A tool argument exceeds the maximum string length.")

    elif isinstance(value, dict):
        if len(value) > MAX_ARGUMENTS:
            raise ValueError("Too many entries in a tool argument.")

        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Tool argument keys must be strings.")

            _validate_value(item, depth + 1)

    elif isinstance(value, (list, tuple)):
        if len(value) > MAX_ARGUMENTS:
            raise ValueError("A tool argument contains too many items.")

        for item in value:
            _validate_value(item, depth + 1)

    elif value is not None and not isinstance(
        value, (int, float, bool)
    ):
        raise TypeError(
            f"Unsupported tool argument type: {type(value).__name__}"
        )



def validate_tool_arguments(tool: Any, arguments: dict) -> dict:
    """
    Validate arguments against the registered LangChain tool schema.

    Explicitly rejects unknown fields before Pydantic validation.
    """
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a dictionary.")

    if len(arguments) > MAX_ARGUMENTS:
        raise ValueError("Too many tool arguments.")

    _validate_value(arguments)

    input_schema = tool.get_input_schema()

    if not hasattr(input_schema, "model_validate"):
        raise TypeError(
            "Tool does not provide a supported Pydantic input schema."
        )

    # Explicitly reject fields not declared in the tool schema.
    allowed_fields = set(input_schema.model_fields.keys())
    supplied_fields = set(arguments.keys())

    unknown_fields = supplied_fields - allowed_fields

    if unknown_fields:
        raise ValueError(
            f"Unknown tool arguments: {sorted(unknown_fields)}"
        )

    validated = input_schema.model_validate(arguments)

    return validated.model_dump(exclude_unset=True)



def check_tool_permission(
    tool_name: str,
    approved_mutating_tools: set[str] | None = None,
) -> bool:
    """
    Check whether a tool is permitted to execute.

    Read-only tools are allowed.
    Mutating tools require explicit approval by name.
    """
    approved_mutating_tools = approved_mutating_tools or set()

    if tool_name in MUTATING_TOOL_NAMES:
        return tool_name in approved_mutating_tools

    return True


def validate_registered_tool(tool: Any) -> None:
    """Ensure a registered tool exposes the expected interface."""

    if not hasattr(tool, "name") or not isinstance(tool.name, str):
        raise TypeError("Registered tool must have a valid name.")

    if not hasattr(tool, "invoke") or not callable(tool.invoke):
        raise TypeError("Registered tool must provide an invoke() method.")

    if not hasattr(tool, "get_input_schema"):
        raise TypeError("Registered tool must provide an input schema.")
