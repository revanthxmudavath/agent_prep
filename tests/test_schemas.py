import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.harness.schemas import (
    AgentState,
    Message,
    RunLimits,
    ToolCall,
    ToolDecision,
)


def test_invalid_message_role_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Message.model_validate(
            {
                "role": "invalid_role",
                "content": "Hello",
            }
        )


def test_tool_decision_without_tool_call_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ToolDecision.model_validate(
            {
                "kind": "tool_call",
            }
        )


def test_negative_step_limit_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RunLimits(max_steps=-1)


def test_empty_tool_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ToolCall(
            id="call_001",
            name="",
            arguments={},
        )


def test_run_status_accepts_declared_values() -> None:
    valid_statuses = [
        "pending",
        "running",
        "completed",
        "failed",
        "limit_exceeded",
    ]

    for status in valid_statuses:
        state = AgentState.model_validate(
            {"status": status}
        )
        assert state.status == status


def test_run_status_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError):
        AgentState.model_validate(
            {"status": "cancelled"}
        )