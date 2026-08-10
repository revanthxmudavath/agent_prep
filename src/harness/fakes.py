from typing import Any

from .schemas import Message, ModelDecision, ToolCall
from .tools import TOOL_DEFINITIONS


class ScriptedModel:
    def __init__(self, decisions: list[ModelDecision]):
        self._decisions = iter(decisions)

    def generate(self, messages: list[Message]) -> ModelDecision:
        try:
            return next(self._decisions)
        except StopIteration:
            raise RuntimeError("No more scripted decisions available.")


class FakeToolEnvironment:
    def has_tool(self, name: str) -> bool:
        return name in TOOL_DEFINITIONS

    def validate_arguments(
        self,
        call: ToolCall,
    ) -> dict[str, Any]:
        definition = TOOL_DEFINITIONS[call.name]
        validated = definition.arguments_model.model_validate(
            call.arguments
        )
        return validated.model_dump()

    def execute(self, call: ToolCall) -> dict: 
        definition = TOOL_DEFINITIONS.get(call.name)

        validation_arguments = definition.arguments_model.model_validate(call.arguments)

        return definition.function(**validation_arguments.model_dump())