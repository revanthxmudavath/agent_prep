import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.harness.fakes import (
    FakeToolEnvironment,
    ScriptedModel,
)
from src.harness.runner import AgentRunner
from src.harness.schemas import (
    FinalDecision,
    RunLimits,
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


def count_events(
    result: RunResult,
    event_type: str,
) -> int:
    return sum(
        event.event_type == event_type
        for event in result.trajectory
    )


def test_step_limit_stops_loop() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {"brand": "Nike"},
            ),
            make_tool_decision(
                "call_002",
                "get_brand_profile",
                {"brand": "Nike"},
            ),
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
        limits=RunLimits(
            max_steps=1,
            max_model_calls=5,
            max_tool_calls=4,
        ),
    )

    result = runner.run("Keep using the tool.")

    assert result.status == "limit_exceeded"
    assert result.error_code == "run_limit_exceeded"
    assert result.metrics.steps == 1
    assert count_events(
        result,
        "tool_execution_started",
    ) == 1


def test_model_call_limit_stops_loop() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {"brand": "Nike"},
            ),
            make_tool_decision(
                "call_002",
                "get_brand_profile",
                {"brand": "Nike"},
            ),
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
        limits=RunLimits(
            max_steps=5,
            max_model_calls=1,
            max_tool_calls=4,
        ),
    )

    result = runner.run("Keep using the tool.")

    assert result.status == "limit_exceeded"
    assert result.error_code == "run_limit_exceeded"
    assert result.metrics.model_calls == 1
    assert count_events(
        result,
        "model_call_started",
    ) == 1


def test_tool_call_limit_stops_before_extra_execution() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {"brand": "Nike"},
            ),
            make_tool_decision(
                "call_002",
                "get_brand_profile",
                {"brand": "Adidas"},
            ),
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
        limits=RunLimits(
            max_steps=5,
            max_model_calls=5,
            max_tool_calls=1,
        ),
    )

    result = runner.run("Use two tools.")

    assert result.status == "limit_exceeded"
    assert result.metrics.steps == 2
    assert result.metrics.tool_calls == 1
    assert count_events(
        result,
        "tool_execution_started",
    ) == 1


def test_limit_failure_has_terminal_events() -> None:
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
        limits=RunLimits(max_steps=1),
    )

    result = runner.run("Keep going.")

    event_types = [
        event.event_type
        for event in result.trajectory
    ]

    assert "limit_exceeded" in event_types
    assert event_types[-1] == "run_finished"
    assert (
        result.trajectory[-1].payload["status"]
        == "limit_exceeded"
    )


def test_known_tool_with_valid_arguments_executes() -> None:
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

    result = runner.run("Get Nike's profile.")

    assert result.status == "completed"
    assert result.metrics.tool_calls == 1
    assert count_events(
        result,
        "tool_execution_started",
    ) == 1
    assert count_events(
        result,
        "tool_execution_finished",
    ) == 1


def test_unknown_tool_does_not_execute() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "unknown_tool",
                {},
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run("Use an unknown tool.")

    assert result.status == "failed"
    assert result.error_code == "unknown_tool"
    assert result.metrics.tool_calls == 0
    assert count_events(
        result,
        "tool_execution_started",
    ) == 0


def test_missing_required_argument_does_not_execute() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {},
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run("Get a brand profile.")

    assert result.status == "failed"
    assert result.error_code == "invalid_tool_arguments"
    assert result.metrics.tool_calls == 0
    assert result.metrics.invalid_tool_arguments == 1
    assert count_events(
        result,
        "tool_execution_started",
    ) == 0


def test_incorrect_argument_type_does_not_execute() -> None:
    model = ScriptedModel(
        [
            make_tool_decision(
                "call_001",
                "get_brand_profile",
                {"brand": 123},
            )
        ]
    )

    runner = AgentRunner(
        model=model,
        environment=FakeToolEnvironment(),
    )

    result = runner.run("Get a brand profile.")

    assert result.status == "failed"
    assert result.error_code == "invalid_tool_arguments"
    assert result.metrics.tool_calls == 0
    assert count_events(
        result,
        "tool_execution_started",
    ) == 0