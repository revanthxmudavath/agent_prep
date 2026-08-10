from typing import Any, Protocol

from .schemas import Message, ModelDecision, ToolCall


class ModelClient(Protocol):
    def generate(self, messages: list[Message]) -> ModelDecision:
        """
        Receives conversations and returns final answer or tool call.
        """
        
        ...

class ToolEnvironment(Protocol):
    def has_tool(self, name: str) -> bool:
        """
        Checks if the tool is available in the environment.
        """
        ...

    def validate_arguments(self, call: ToolCall) -> dict[str, Any]:
        """
        Validates the tool call arguments and returns the validated arguments.
        Raises an exception if the arguments are invalid.
        """
        ...

    def execute(self, call: ToolCall) -> dict:
        """
        Executes the tool call and returns the result.
        """
        ...