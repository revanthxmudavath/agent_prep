from typing import Any, Protocol

from .schemas import Message, ModelDecision, ToolCall


class ModelClient(Protocol):
    def generate(
        self,
        messages: list[Message],
    ) -> ModelDecision:
        ...


class ToolEnvironment(Protocol):
    def has_tool(self, name: str) -> bool:
        ...

    def validate_arguments(
        self,
        call: ToolCall,
    ) -> dict[str, Any]:
        ...

    def execute(
        self,
        call: ToolCall,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        ...