from typing import Any

from .schemas import Message, ModelDecision, ToolCall
from .tools import TOOL_DEFINITIONS


class ScriptedModel:
    def __init__(
        self,
        decisions: list[ModelDecision],
    ) -> None:
        self._decisions = iter(decisions)

    def generate(
        self,
        messages: list[Message],
    ) -> ModelDecision:
        try:
            return next(self._decisions)
        except StopIteration as exc:
            raise RuntimeError(
                "Model script exhausted"
            ) from exc


class FakeToolEnvironment:
    def has_tool(self, name: str) -> bool:
        return name in TOOL_DEFINITIONS

    def validate_arguments(
        self,
        call: ToolCall,
    ) -> dict[str, Any]:
        definition = TOOL_DEFINITIONS[call.name]

        validated = (
            definition.arguments_model.model_validate(
                call.arguments
            )
        )

        return validated.model_dump()

    def execute(
        self,
        call: ToolCall,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        definition = TOOL_DEFINITIONS[call.name]

        return definition.function(**arguments)