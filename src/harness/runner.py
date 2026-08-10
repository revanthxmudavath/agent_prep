"""
The runner owns the agent loop.

It asks the model for decisions, enforces operational limits,
coordinates tool validation and execution, and returns structured results.
"""

import json
from time import perf_counter
from typing import Any

from pydantic import ValidationError

from .protocols import ModelClient, ToolEnvironment
from .schemas import (
    AgentState,
    Message,
    Role,
    RunLimits,
    RunResult,
    TrajectoryEvent,
)


class HarnessError(Exception):
    error_code: str


class UnknownToolError(HarnessError):
    error_code = "unknown_tool"


class InvalidToolArgumentsError(HarnessError):
    error_code = "invalid_tool_arguments"


class ToolExecutionError(HarnessError):
    error_code = "tool_execution_error"


class RunLimitExceeded(HarnessError):
    error_code = "run_limit_exceeded"


class AgentRunner:
    def __init__(
        self,
        model: ModelClient,
        environment: ToolEnvironment,
        limits: RunLimits | None = None,
    ) -> None:
        self.model = model
        self.environment = environment
        self.limits = limits or RunLimits()
        self.last_result: RunResult | None = None

    def _record(
        self,
        state: AgentState,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        state.trajectory.append(
            TrajectoryEvent(
                sequence=len(state.trajectory) + 1,
                event_type=event_type,
                payload=payload or {},
            )
        )

    def _add_message(
        self,
        state: AgentState,
        message: Message,
    ) -> None:
        state.messages.append(message)

        payload: dict[str, Any] = {
            "role": message.role.value,
            "has_content": bool(message.content),
        }

        if message.tool_call is not None:
            payload["tool_name"] = message.tool_call.name

        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id

        self._record(state, "message_added", payload)

    def _raise_limit(
        self,
        state: AgentState,
        message: str,
    ) -> None:
        self._record(
            state,
            "limit_exceeded",
            {"message": message},
        )
        raise RunLimitExceeded(message)

    def _check_limits(
        self,
        state: AgentState,
        started_at: float,
    ) -> None:
        if state.metrics.steps >= self.limits.max_steps:
            self._raise_limit(
                state,
                "Maximum step limit reached",
            )

        if state.metrics.model_calls >= self.limits.max_model_calls:
            self._raise_limit(
                state,
                "Maximum model-call limit reached",
            )

        elapsed = perf_counter() - started_at
        if elapsed >= self.limits.max_wall_time_seconds:
            self._raise_limit(
                state,
                "Maximum wall-time limit reached",
            )

    def _build_result(
        self,
        state: AgentState,
    ) -> RunResult:
        return RunResult(
            status=state.status,
            messages=state.messages,
            metrics=state.metrics,
            trajectory=state.trajectory,
            final_answer=state.final_answer,
            error_code=state.error_code,
            error_message=state.error_message,
        )

    def _finish(
        self,
        state: AgentState,
        started_at: float,
    ) -> RunResult:
        state.metrics.latency_ms = (
            perf_counter() - started_at
        ) * 1000.0

        self._record(
            state,
            "run_finished",
            {
                "status": state.status,
                "error_code": state.error_code,
            },
        )

        result = self._build_result(state)
        self.last_result = result
        return result

    def run(self, user_input: str) -> RunResult:
        started_at = perf_counter()
        state = AgentState(status="running")

        self._record(state, "run_started")

        self._add_message(
            state,
            Message(
                role=Role.USER,
                content=user_input,
            ),
        )

        try:
            while state.status == "running":
                self._check_limits(state, started_at)

                self._record(
                    state,
                    "model_call_started",
                    {
                        "model_call": (
                            state.metrics.model_calls + 1
                        )
                    },
                )

                decision = self.model.generate(state.messages)

                state.metrics.model_calls += 1
                state.metrics.steps += 1

                decision_payload: dict[str, Any]

                if decision.kind == "final":
                    decision_payload = {
                        "kind": "final",
                        "content_length": len(
                            decision.content
                        ),
                    }
                else:
                    decision_payload = {
                        "kind": "tool_call",
                        "tool_name": (
                            decision.tool_call.name
                        ),
                        "tool_call_id": (
                            decision.tool_call.id
                        ),
                    }

                self._record(
                    state,
                    "model_decision",
                    decision_payload,
                )

                if decision.kind == "final":
                    self._add_message(
                        state,
                        Message(
                            role=Role.ASSISTANT,
                            content=decision.content,
                        ),
                    )

                    state.final_answer = decision.content
                    state.status = "completed"

                    self._record(
                        state,
                        "final_answer",
                        {
                            "content_length": len(
                                decision.content
                            )
                        },
                    )
                    break

                tool_call = decision.tool_call

                self._add_message(
                    state,
                    Message(
                        role=Role.ASSISTANT,
                        tool_call=tool_call,
                    ),
                )

                if (
                    state.metrics.tool_calls
                    >= self.limits.max_tool_calls
                ):
                    self._raise_limit(
                        state,
                        "Maximum tool-call limit reached",
                    )

                self._record(
                    state,
                    "tool_validation_started",
                    {"tool_name": tool_call.name},
                )

                if not self.environment.has_tool(
                    tool_call.name
                ):
                    self._record(
                        state,
                        "tool_validation_failed",
                        {
                            "tool_name": tool_call.name,
                            "reason": "unknown_tool",
                        },
                    )
                    raise UnknownToolError(
                        f"Unknown tool: {tool_call.name}"
                    )

                try:
                    validated_arguments = (
                        self.environment.validate_arguments(
                            tool_call
                        )
                    )
                except ValidationError as exc:
                    state.metrics.invalid_tool_arguments += 1

                    self._record(
                        state,
                        "tool_validation_failed",
                        {
                            "tool_name": tool_call.name,
                            "reason": "invalid_arguments",
                        },
                    )

                    raise InvalidToolArgumentsError(
                        "Invalid arguments for tool: "
                        f"{tool_call.name}"
                    ) from exc

                self._record(
                    state,
                    "tool_execution_started",
                    {"tool_name": tool_call.name},
                )

                try:
                    tool_result = self.environment.execute(
                        tool_call,
                        validated_arguments,
                    )

                    serialized_result = json.dumps(
                        tool_result,
                        sort_keys=True,
                    )
                except Exception as exc:
                    self._record(
                        state,
                        "tool_execution_failed",
                        {
                            "tool_name": tool_call.name,
                            "error_type": (
                                type(exc).__name__
                            ),
                        },
                    )

                    raise ToolExecutionError(
                        "Tool execution failed: "
                        f"{tool_call.name}"
                    ) from exc

                state.metrics.tool_calls += 1

                self._record(
                    state,
                    "tool_execution_finished",
                    {"tool_name": tool_call.name},
                )

                self._add_message(
                    state,
                    Message(
                        role=Role.TOOL,
                        content=serialized_result,
                        tool_call_id=tool_call.id,
                    ),
                )

        except HarnessError as exc:
            if isinstance(exc, RunLimitExceeded):
                state.status = "limit_exceeded"
            else:
                state.status = "failed"

            state.error_code = exc.error_code
            state.error_message = str(exc)

        except Exception as exc:
            state.status = "failed"
            state.error_code = "unexpected_error"
            state.error_message = (
                "Unexpected programming error"
            )

            self._record(
                state,
                "unexpected_error",
                {
                    "error_type": type(exc).__name__,
                },
            )

            self._finish(state, started_at)
            raise

        return self._finish(state, started_at)