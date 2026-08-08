from datetime import timezone, datetime
from enum import StrEnum
from typing import Any, Literal 

from pydantic import BaseModel, Field

class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

class ToolCall(BaseModel):
    id: str
    name: str = Field(min_length=1)
    arguments: dict[str, Any]

class Message(BaseModel):
    role: Role
    content: str = ""
    tool_call: ToolCall | None = None
    tool_call_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict) # Creates a new list or dictionary for every instance.

class FinalDecision(BaseModel):
    kind: Literal['final']
    content: str

class ToolDecision(BaseModel):
    kind: Literal['tool_call']
    tool_call: ToolCall 

ModelDecision = FinalDecision | ToolDecision

class RunLimits(BaseModel):
    max_steps: int = Field(default=5, ge=1)
    max_model_calls: int = Field(default=5, ge=1)
    max_tool_calls: int = Field(default=4, ge=0)
    max_wall_time_seconds: float = Field(default=30.0, gt=0)


class RunMetrics(BaseModel):
    steps: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    invalid_tool_arguments: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0

RunStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "limit_exceeded",
]

class TrajectoryEvent(BaseModel):
    sequence: int
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)

class AgentState(BaseModel):
    status: RunStatus = "pending"
    messages: list[Message] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    trajectory: list[TrajectoryEvent] = Field(default_factory=list)
    final_answer: str | None = None 
    error_code: str | None = None 
    error_message: str | None = None

class RunResult(BaseModel):
    status: RunStatus
    messages: list[Message]
    metrics: RunMetrics
    trajectory: list[TrajectoryEvent]
    final_answer: str | None = None
    error_code: str | None = None
    error_message: str | None = None


class EvalExpectation(BaseModel):
    status: RunStatus
    tools: list[str] = Field(default_factory=list)
    max_steps: int = Field(ge=1)
    terminal_error: str | None = None


class EvalCase(BaseModel):
    id: str = Field(min_length=1)
    description: str
    input: str
    model_script: list[ModelDecision]
    expected: EvalExpectation
    tags: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    case_id: str
    passed: bool
    grades: dict[str, bool]
    result: RunResult