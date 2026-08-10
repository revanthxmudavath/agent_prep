# Day 1 Agent Harness Architecture

## What the model owns

The model decides what the agent wants to do next.

It may return:

- A final answer.
- A request to call a tool.

The model does not execute tools, enforce limits, manage state, or decide whether a tool call is valid.

For Day 1, `ScriptedModel` replaces a real language model. It returns predefined decisions so evaluations remain deterministic.

## What the harness owns

The harness runner owns the control loop.

Its responsibilities include:

- Maintaining conversation messages.
- Calling the model.
- Processing model decisions.
- Checking operational limits.
- Coordinating tool validation and execution.
- Converting expected failures into structured results.
- Recording metrics and trajectory events.
- Determining when the run terminates.

The harness decides when a tool may execute, but it does not contain tool-specific behavior.

## What the tool environment owns

The tool environment owns the available tool registry and tool execution details.

Its responsibilities include:

- Checking whether a tool exists.
- Selecting the correct argument schema.
- Validating arguments with Pydantic.
- Calling the corresponding Python function.
- Returning the tool result.

Tool-specific `if/elif` logic is kept out of the runner.

## Message versus state versus trajectory

A message is information exchanged during the agent conversation.

Examples include:

- A user request.
- An assistant final answer.
- An assistant tool call.
- A tool observation.

State is the complete mutable condition of one run.

It contains:

- Current status.
- Conversation messages.
- Metrics.
- Trajectory events.
- Final answer.
- Error information.

A trajectory is an ordered observability log showing what happened during the run.

Each trajectory event contains:

- A sequence number.
- A timestamp.
- An event type.
- A structured payload.

Messages are used by the model. State controls the run. Trajectory events explain the run after it happens.

## Run termination conditions

A run terminates when one of the following occurs:

1. The model returns a final answer.
2. The model requests an unknown tool.
3. Tool arguments fail validation.
4. Tool execution fails.
5. The maximum step limit is reached.
6. The maximum model-call limit is reached.
7. The maximum tool-call limit is reached.
8. The maximum wall-time limit is reached.
9. An unexpected programming error occurs.

Successful final answers produce the `completed` status.

Expected harness errors produce either `failed` or `limit_exceeded`.

Unexpected programming errors are recorded and then re-raised.

## Expected versus unexpected errors

Expected errors are operational conditions the harness knows how to represent.

Examples include:

- `unknown_tool`
- `invalid_tool_arguments`
- `tool_execution_error`
- `run_limit_exceeded`

Expected errors become structured `RunResult` objects and do not crash the evaluation process.

Unexpected errors indicate programming defects or broken assumptions.

For example, an exhausted model script is unexpected because the model did not provide enough decisions to finish the run. The runner records the error, saves its latest result, and re-raises the original exception.

## What is sent to the model

The model receives only the ordered list of conversation messages.

These may include:

- User messages.
- Assistant tool-call messages.
- Tool observations.
- Previous assistant messages.

The model does not receive:

- Evaluation expectations.
- Grader results.
- Run metrics.
- Trajectory events.
- Internal error objects.
- Artifact paths.

This separation prevents evaluation answers from leaking into model behavior.

## What is retained only for observability

The following information is retained for monitoring and evaluation:

- Event sequence numbers.
- Event timestamps.
- Model-call counts.
- Tool-call counts.
- Step counts.
- Invalid-argument counts.
- Latency.
- Terminal status.
- Structured error codes.
- Evaluation grades.

Trajectory payloads avoid storing complete message content, tool arguments, tool results, API keys, or secrets.

Token counts remain `null` because Day 1 does not use a real model provider.

Estimated model cost remains `$0.00`.

## Evaluation dataset schema

Each line in `evals/day01_cases.jsonl` is one independent evaluation case.

Each case contains:

- `id`: stable case identifier.
- `description`: behavior being evaluated.
- `input`: simulated user request.
- `model_script`: deterministic model decisions.
- `expected.status`: required terminal status.
- `expected.tools`: required tool-execution sequence.
- `expected.max_steps`: maximum allowed steps.
- `expected.terminal_error`: required error code or `null`.
- `tags`: labels used to group cases.

The deterministic graders check:

- Terminal status.
- Tool sequence.
- Step limit.
- Terminal error code.

Operational metrics such as trajectory completeness and latency are reported separately from behavioral pass/fail results.

## Known limitations

Day 1 intentionally has several limitations:

- No real LLM provider is used.
- Model decisions are scripted.
- Tools return deterministic fake data.
- Execution is synchronous.
- State is stored only in memory.
- There is no retry or recovery policy.
- There is no streaming.
- There is no concurrency.
- There is no persistent database.
- There is no authentication or authorization layer.
- Token usage is not available.
- Model cost is not estimated.
- Prompt-injection defenses are not implemented yet.
- Tool-result schemas are not separately validated.
- The harness supports only one tool call per model decision.

These limitations keep Day 1 focused on contracts, control flow, observability, and deterministic evaluation.

## Architecture diagram

```text
                  ┌──────────────────┐
User ────────────▶│ Harness Runner   │
                  └─────────┬────────┘
                            │ messages
                            ▼
                  ┌──────────────────┐
                  │ Model Client     │
                  └─────────┬────────┘
                            │ decision
              ┌─────────────┴─────────────┐
              │                           │
              ▼                           ▼
        Final Answer                  Tool Call
                                          │
                                          ▼
                                Validate name/args
                                          │
                                          ▼
                                Tool Environment
                                          │
                                          ▼
                                   Observation
                                          │
                                          └────▶ next loop
```