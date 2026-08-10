import json
from typing import Any
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import pytest

from evals.run_day01 import load_cases, run_case
from src.harness.fakes import (
    FakeToolEnvironment,
    ScriptedModel,
)
from src.harness.runner import AgentRunner
from src.harness.schemas import (
    FinalDecision,
    Role,
    RunResult,
    ToolCall,
    ToolDecision,
)


def make_tool_decision(
    call_id: str,
    name: str,
    arguments: dict[str, Any],
) -> ToolDecision:
    return ToolDecision(
        kind="tool_call",
        tool_call=ToolCall(
            id=call_id,
            name=name,
            arguments=arguments,
        ),
    )


def event_types(result: RunResult) -> list[str]:
    return [
        event.event_type
        for event in result.trajectory
    ]


def test_all_day01_eval_cases_pass() -> None:
    cases = load_cases()
    results = []

    for case in cases:
        result, unhandled = run_case(case)

        assert not unhandled
        results.append(result)

    failures = {
        result.case_id: result.grades
        for result in results
        if not result.passed
    }

    assert len(results) == 8
    assert failures == {}


def test_final_answer_completes_run() -> None:
    model = ScriptedModel(
        [
            FinalDecision(
                kind="final",
                content="Hello!",
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run("Hello")

    assert result.status == "completed"
    assert result.final_answer == "Hello!"
    assert result.error_code is None
    assert result.metrics.steps == 1
    assert [
        message.role
        for message in result.messages
    ] == [
        Role.USER,
        Role.ASSISTANT,
    ]


def test_tool_observation_then_final_answer() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {"brand": "Nike"},
            ),
            FinalDecision(
                kind="final",
                content="Nike is a sportswear brand.",
            ),
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run(
        "Get the brand profile for Nike."
    )

    assert result.status == "completed"
    assert result.metrics.steps == 2
    assert result.metrics.tool_calls == 1

    assert [
        message.role
        for message in result.messages
    ] == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
    ]

    tool_message = result.messages[2]
    observation = json.loads(tool_message.content)

    assert tool_message.tool_call_id == "call_001"
    assert observation["brand"] == "Nike"
    assert observation["category"] == "sportswear"


def test_tool_exception_returns_structured_failure() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "always_fails",
                {},
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run("Run the failing tool.")

    assert result.status == "failed"
    assert result.error_code == "tool_execution_error"
    assert result.metrics.tool_calls == 0
    assert "tool_execution_started" in event_types(
        result
    )
    assert "tool_execution_failed" in event_types(
        result
    )
    assert event_types(result)[-1] == "run_finished"


def test_complete_trajectory_serializes_and_reloads() -> None:
    model = ScriptedModel(
        [
            FinalDecision(
                kind="final",
                content="Done",
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    original = runner.run("Finish immediately.")

    serialized = original.model_dump_json()
    restored = RunResult.model_validate_json(serialized)

    assert restored == original
    assert restored.trajectory[0].event_type == (
        "run_started"
    )
    assert restored.trajectory[-1].event_type == (
        "run_finished"
    )


def test_extra_tool_arguments_are_rejected() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {
                    "brand": "Nike",
                    "unexpected": "value",
                },
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run(
        "Call the tool with extra arguments."
    )

    assert result.status == "failed"
    assert result.error_code == "invalid_tool_arguments"
    assert result.metrics.tool_calls == 0
    assert "tool_execution_started" not in event_types(
        result
    )


class NonJsonToolEnvironment:
    def has_tool(self, name: str) -> bool:
        return name == "return_non_json"

    def validate_arguments(
        self,
        call: ToolCall,
    ) -> dict[str, Any]:
        assert call.name == "return_non_json"
        return {}

    def execute(
        self,
        call: ToolCall,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        assert call.name == "return_non_json"
        assert arguments == {}

        return {
            "value": object(),
        }


def test_non_json_tool_result_is_structured_failure() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "return_non_json",
                {},
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=NonJsonToolEnvironment(),
    )

    result = runner.run(
        "Return a non-JSON-compatible value."
    )

    assert result.status == "failed"
    assert result.error_code == "tool_execution_error"
    assert result.metrics.tool_calls == 0
    assert "tool_execution_started" in event_types(
        result
    )
    assert "tool_execution_failed" in event_types(
        result
    )


def test_exhausted_model_script_is_reraised() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {"brand": "Nike"},
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    with pytest.raises(
        RuntimeError,
        match="Model script exhausted",
    ):
        runner.run(
            "Use a tool but never give a final answer."
        )

    assert runner.last_result is not None
    assert runner.last_result.status == "failed"
    assert (
        runner.last_result.error_code
        == "unexpected_error"
    )
    assert "unexpected_error" in event_types(
        runner.last_result
    )
    assert event_types(
        runner.last_result
    )[-1] == "run_finished"