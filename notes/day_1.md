## Day - 1

## Concepts 

1. Message : A message is one item exchanged within the run
```
{
    "role": "user",
    "content": "Get the profile for Nike."
}
```

2. State : State represents the harness’s current operational condition
```
{
    "run_id": "...",
    "status": "running",
    "step_count": 2,
    "model_calls": 2,
    "tool_calls": 1,
    "messages": [...]
}
```

3. Trajectory : Chronological record of what actually happened
```
run_started
message_added
model_called
model_response_received
tool_call_validated
tool_started
tool_finished
final_answer
run_finished
```

4. Observation : Result returned by the environment after a tool executes
```
{
    "tool_call_id": "call_123",
    "tool_name": "get_brand_profile",
    "output": {
        "brand": "Nike",
        "category": "sportswear"
    }
}
```

5. Termination Condition: Stopping conditions like:
   - Final answer produced
   - Max steps reached
   - Max model calls reached 
   - Max tool calls reached
   - Wall-clock timeout
   - Invalid behavior becoming unrecoverable 
   - Tool execution fails 
   - Human approval rejected

6. Failure Boundaries : Separate these:
   - Model failure
   - Tool selection failure 
   - Argument validation failure 
   - Tool runtime failure 
   - Harness failure 
   - Eval failure 
   - Persistance failure 

## Readings

1. Minimal agent loop

```
SWE-agent/mini-swe-agent/src/minisweagent/agents/default.py
```
## Mini-SWE-Agent: Configuration and Execution Flow

### 1. `AgentConfig`

`AgentConfig` is a Pydantic model that defines the agent’s runtime settings.

| Configuration                   | Purpose                                                                |
| ------------------------------- | ---------------------------------------------------------------------- |
| `system_template`               | Template used to generate the initial system message.                  |
| `instance_template`             | Template used to generate the first user/task message.                 |
| `step_limit`                    | Maximum number of model calls or reasoning steps. `0` means unlimited. |
| `cost_limit`                    | Maximum permitted model/API cost. Default: `$3.00`.                    |
| `wall_time_limit_seconds`       | Maximum total runtime in seconds. `0` means unlimited.                 |
| `max_consecutive_format_errors` | Stops the agent after repeated output-format failures. Default: `3`.   |
| `output_path`                   | Optional file path where the complete agent trajectory is saved.       |

---

## 2. `run()`: Main Agent Loop

The `run()` method controls the complete lifecycle of the agent.

### Initialization

It first stores the task and any additional variables:

```python
self.extra_template_vars |= {"task": task, **kwargs}
```

It then clears previous messages and creates the initial conversation:

1. System message generated from `system_template`
2. User message generated from `instance_template`

### Execution Loop

The agent repeatedly calls:

```python
self.step()
```

Each successful step resets the consecutive format-error counter.

The loop continues until the latest message has:

```python
role == "exit"
```

The final result is returned from the `extra` field of the exit message:

```python
{
    "exit_status": ...,
    "submission": ...
}
```

---

## 3. Error Handling Inside `run()`

### `FormatError`

A `FormatError` occurs when the model response cannot be parsed into the expected action format.

Because the model call has already been billed, the cost is manually added:

```python
self.cost += e.messages[0].get("extra", {}).get("cost", 0.0)
```

The consecutive error count is incremented.

When the configured threshold is reached, the agent adds an exit message with:

```python
exit_status = "RepeatedFormatError"
```

Otherwise, the error messages are added to the conversation so the model can attempt to correct its output.

### `InterruptAgentFlow`

This is an expected control-flow interruption. Its messages are added to the trajectory, but the exception is not treated as an unexpected failure.

### Unexpected Exceptions

Any other exception is passed to:

```python
self.handle_uncaught_exception(e)
```

The exception is then re-raised.

### Saving

The trajectory is saved in the `finally` block:

```python
self.save(self.config.output_path)
```

This means agent state is persisted after every loop iteration, even when an error occurs.

---

## 4. `step()`: One Agent Iteration

A single agent step has two stages:

```python
return self.execute_actions(self.query())
```

1. `query()` asks the language model for the next response and actions.
2. `execute_actions()` runs those actions in the environment.

This creates the standard agent loop:

```text
Model query
    ↓
Action generation
    ↓
Environment execution
    ↓
Observation messages
    ↓
Next model query
```

---

## 5. `query()`: Limits and Model Call

Before calling the model, `query()` checks three limits.

### Step Limit

```python
self.config.step_limit <= self.n_calls
```

Stops the agent when the maximum number of model calls has been reached.

### Cost Limit

```python
self.config.cost_limit <= self.cost
```

Stops the agent once its accumulated cost reaches or exceeds the configured limit.

Both produce:

```python
exit_status = "LimitsExceeded"
```

### Wall-Time Limit

The elapsed runtime is calculated using:

```python
time.time() - self._start_time
```

When the time limit is reached, the agent exits with:

```python
exit_status = "TimeExceeded"
```

### Model Query

After passing the checks:

```python
self.n_calls += 1
message = self.model.query(self.messages)
```

The returned model cost is added to the total:

```python
self.cost += message.get("extra", {}).get("cost", 0.0)
```

The model message is then appended to the trajectory.

---

## 6. `execute_actions()`: Tool and Environment Execution

The model response may contain actions under:

```python
message["extra"]["actions"]
```

Each action is executed through the environment:

```python
self.env.execute(action)
```

The outputs are converted into observation messages using:

```python
self.model.format_observation_messages(...)
```

These observations are added to the message history and later provided to the model during the next step.

If the model returns no actions, the action list defaults to an empty list.

---

## 7. `serialize()`: Creating the Trajectory Record

`serialize()` converts the complete agent state into a JSON-compatible dictionary.

The saved data includes:

### Model Statistics

```python
{
    "instance_cost": self.cost,
    "api_calls": self.n_calls
}
```

### Agent Configuration

Includes the serialized `AgentConfig` and the fully qualified agent class name.

### Final Result

Stores:

```python
"exit_status"
"submission"
```

These values are extracted from the latest message.

### Message History

```python
"messages": self.messages
```

This contains the full sequence of:

* System messages
* User messages
* Model responses
* Actions
* Observations
* Errors
* Exit messages

### Additional State

The serialized agent data is recursively merged with:

```python
self.model.serialize()
self.env.serialize()
```

This allows model-specific and environment-specific state to be included in the same trajectory file.

---

## 8. `save()`: Persisting Agent State

`save()` first calls:

```python
data = self.serialize(...)
```

When an output path is configured, it:

1. Creates missing parent directories.
2. Converts the trajectory into formatted JSON.
3. Writes it to disk.

```python
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(data, indent=2))
```

When no path is configured, the data is returned without writing a file.

---

## Complete Agent Lifecycle

```text
run(task)
   ↓
Render system and task templates
   ↓
Add initial messages
   ↓
Check step, cost, and time limits
   ↓
Query language model
   ↓
Extract and execute actions
   ↓
Add environment observations
   ↓
Save complete trajectory
   ↓
Repeat until an exit message appears
   ↓
Return exit status and submission
```

## Key Design Characteristics

* **Iterative agent loop:** The model reasons, acts and receives observations repeatedly.
* **Limit enforcement:** Execution is bounded by model calls, cost and wall-clock time.
* **Format-error recovery:** The model can retry after malformed responses.
* **Durable trajectories:** State is saved after every iteration.
* **Modular architecture:** Model logic, environment execution and agent control are separated.
* **Structured termination:** Every completed run returns an `exit_status` and `submission`.
* **Reproducibility and debugging:** The full message and action history is stored as a trajectory.

2. Component Contracts 
   
```
mini-swe-agent/src/minisweagent/__init__.py
```
                 Agent
                   │
           coordinates both
          ┌────────┴────────┐
          ▼                 ▼
        Model          Environment
          │                 │
 generates actions     executes actions
          │                 │
          └──── observations┘

## The interaction flow is:

Agent receives task
        ↓
Model receives conversation history
        ↓
Model generates one or more actions
        ↓
Environment executes the actions
        ↓
Environment returns outputs
        ↓
Model formats outputs as observations
        ↓
Agent repeats the loop
        ↓
Agent exits and saves trajectory

## Separation of Responsibilities

Component	Main Responsibility
Model	Communicates with the language model and formats messages.
Environment	Executes model-generated actions and returns results.
Agent	Controls the overall reasoning and execution loop.
Why These Protocols Are Useful
Modularity

The agent does not depend on one specific language model or execution environment.

A different implementation can be substituted as long as it satisfies the protocol.

For example:

agent.model = OpenAIModel(...)
agent.env = DockerEnvironment(...)

could be replaced with:

agent.model = AnthropicModel(...)
agent.env = LocalShellEnvironment(...)

without changing the core agent loop.

## Static Type Checking

Tools such as mypy and Pyright can verify that implementations provide all required methods.

Loose Coupling

The model, agent and environment communicate through clearly defined interfaces rather than depending on each other’s internal implementation.

Testability

Mock implementations can be created for testing.

For example:

class FakeModel:
    def query(self, messages, **kwargs):
        return {"role": "assistant", "content": "test"}

The fake class does not need to inherit from Model; it only needs to match its structure.

## Key Takeaway

These protocols define the architectural boundaries of mini-SWE-agent:

Model:
Reason and produce actions

Environment:
Execute actions and return outputs

Agent:
Coordinate the complete loop and persist results

Together, they allow the framework to remain modular, interchangeable, testable and type-safe.

3. Managed Agent-Loop (OpenAI Agents SDK)
   
## Core Idea

The `Runner` manages the complete agent execution loop. Instead of manually writing an agent loop (query → execute tools → observe → repeat), you simply call:

```python
result = await Runner.run(agent, input)
```

The SDK automatically handles:
- Model calls
- Tool execution
- Tool results
- Agent handoffs
- Conversation state
- Turn counting
- Error handling
- Tracing

---

# 1. The Agent Loop

## Execution Flow

```text
User Input
    ↓
Current Agent
    ↓
LLM Call
    ↓
Does response contain...
├── Final Answer → Return Result
├── Tool Calls → Execute Tools → Feed Results Back
└── Handoff → Switch Agent → Continue
```

The runner keeps looping until the agent produces a **final output**.

### Important

A single `Runner.run()` may contain:

- Multiple LLM calls
- Multiple tool executions
- Multiple agent handoffs

But it is still considered **one user conversation turn**.

### Conversation Turn vs Model Turn

```text
Conversation Turn
User → Runner.run() → Final Answer

Inside Runner.run()

LLM Call #1
↓
Tool
↓
LLM Call #2
↓
Handoff
↓
LLM Call #3
↓
Final Output
```

---

# 2. max_turns

## What is a Turn?

A **turn = one LLM invocation**.

It does **not** count:
- Tool calls
- User messages
- Handoffs

Only model invocations.

Example:

```text
LLM
↓
Tool
↓
LLM
↓
Tool
↓
LLM

Total turns = 3
```

### Default

```python
max_turns = 10
```

### Custom

```python
await Runner.run(
    agent,
    input,
    max_turns=5,
)
```

### When exceeded

Raises

```python
MaxTurnsExceeded
```

unless an error handler is provided.

### Disable

```python
max_turns=None
```

---

# 3. Conversation & State Management

The SDK supports four ways to continue conversations.

---

## 1. Manual History

```python
history = result.to_input_list()

history.append(
    {"role":"user","content":"Next question"}
)

Runner.run(agent, history)
```

You manage everything:
- Store history
- Append messages
- Trim old messages

Best for:
- Small applications
- Full control

---

## 2. Sessions

```python
session = SQLiteSession("chat1")

Runner.run(
    agent,
    input,
    session=session
)
```

SDK automatically:

- Loads history
- Adds new messages
- Saves conversation

Best for:
- Chatbots
- Persistent conversations

---

## 3. conversation_id

Conversation stored on OpenAI servers.

```python
Runner.run(
    agent,
    input,
    conversation_id=id
)
```

Best when multiple services share the same conversation.

---

## 4. previous_response_id

Instead of storing the whole conversation, each response links to the previous one.

```text
Response A
      ↓
Response B
      ↓
Response C
```

Lightweight alternative to `conversation_id`.

---

## Don't Mix Strategies

Use **one** of:

- Manual history
- Session
- conversation_id
- previous_response_id

Mixing them can duplicate conversation history.

---

# 4. Error Handling

Runner supports custom handlers for common failures.

```python
error_handlers={
    "max_turns": ...,
    "model_refusal": ...,
    "invalid_final_output": ...
}
```

---

## MaxTurnsExceeded

Occurs when the agent exceeds `max_turns`.

Without handler:

```python
raise MaxTurnsExceeded
```

With handler:

Return a fallback response instead.

---

## ModelRefusal

Model refuses the request.

Instead of crashing, you can return your own fallback output.

---

## Invalid Final Output

Occurs when structured output validation fails.

Example:

Expected

```python
Recipe
```

Model returns

```python
"Hello"
```

Validation fails.

Handler lets you generate a valid fallback object.

---

## Unknown Tool

If the model calls a tool that doesn't exist:

Default:

```python
ModelBehaviorError
```

Optional behavior:

Return an error message back to the model so it can retry with another tool.

---

# 5. Tracing & Observability

Tracing is **enabled by default**.

Every run is recorded for debugging.

---

## Trace Hierarchy

```text
Trace
│
├── Task
│
├── Turn
│   ├── Agent
│   ├── LLM
│   └── Tool
│
└── Turn
    ├── Agent
    └── LLM
```

---

## Trace

Represents one complete workflow.

Example:

```
Customer Support Workflow
```

---

## Span

A single operation inside a trace.

Examples:

- LLM call
- Tool execution
- Guardrail
- Handoff

---

## Useful RunConfig Options

Disable tracing

```python
RunConfig(
    tracing_disabled=True
)
```

Hide sensitive inputs/outputs

```python
RunConfig(
    trace_include_sensitive_data=False
)
```

Name workflow

```python
RunConfig(
    workflow_name="Customer Support"
)
```

Group related traces

```python
RunConfig(
    group_id="conversation_123"
)
```

Useful for:

- Multi-agent workflows
- Production debugging
- Monitoring

---

# Relationship to a Custom Agent Loop

Your own Mini-SWE-Agent loop:

```text
query()
↓
execute_actions()
↓
observe()
↓
repeat
```

OpenAI Runner does exactly the same thing internally.

```text
Runner.run()
    ↓
LLM
    ↓
Tool Execution
    ↓
Observation
    ↓
Repeat
```

The difference is that the SDK manages:

- Loop control
- Tool execution
- Handoffs
- State management
- Error recovery
- Tracing

instead of you writing those components manually.

---

# Key Takeaways

- `Runner.run()` = managed agent loop.
- One run may contain many LLM calls.
- `max_turns` counts **LLM invocations**, not tool calls.
- State can be managed manually, with sessions, `conversation_id`, or `previous_response_id`.
- Error handlers provide graceful recovery for common failures.
- Tracing records every agent, model, tool, and handoff step for debugging.
- The SDK abstracts the same execution pattern you'd implement in a custom agent loop.

4. Evals 

An **eval** consists of **two separate parts**:

1. **Dataset** → The test cases
2. **Evaluator (Eval Class)** → The logic that scores the model

```text
                Eval
                 │
      ┌──────────┴──────────┐
      │                     │
 Dataset (Test Cases)   Evaluator (Scoring Logic)
```

**Why separate them?**

- Reuse the same dataset with different evaluators.
- Reuse the same evaluator on different datasets.
- Easier to maintain and compare results. :contentReference[oaicite:0]{index=0}

---

# 1. Dataset vs Evaluator

## Dataset

Contains only the examples you want to evaluate.

Example:

```text
Question:
What is the capital of France?

Expected:
Paris
```

The dataset **does not decide correctness**.

---

## Evaluator

The evaluator determines whether the model's answer is correct.

Examples:

- Exact Match
- Fuzzy Match
- Includes
- Model-Graded Evaluation

```text
Dataset
    ↓
Model Response
    ↓
Evaluator
    ↓
Score
```

This separation makes the evaluation pipeline modular and reusable. :contentReference[oaicite:1]{index=1}

---

# 2. JSONL Format

Evaluation datasets are stored as **JSON Lines (JSONL)**.

A JSONL file contains:

> **One JSON object per line.**

Example:

```json
{"input":"2+2","ideal":"4"}
{"input":"Capital of Japan","ideal":"Tokyo"}
{"input":"Largest ocean","ideal":"Pacific Ocean"}
```

Each line is an independent evaluation sample.

Advantages:

- Easy to stream
- Easy to append
- Memory efficient
- Large datasets load efficiently :contentReference[oaicite:2]{index=2}

---

# 3. One Independent Case Per Line

Every line should represent **one complete test case**.

✅ Good

```json
{
  "input":"What is 5+7?",
  "ideal":"12"
}
```

✅ Good

```json
{
  "input":"Who wrote Hamlet?",
  "ideal":"William Shakespeare"
}
```

❌ Bad

```text
Case 1 depends on Case 2

or

Line 5 references Line 4
```

Each case should be:

- Independent
- Self-contained
- Runnable by itself
- Order-independent

This makes evaluation deterministic and easy to parallelize.

---

# 4. Required Fields

Most evals require:

```json
{
  "input": "...",
  "ideal": "..."
}
```

### input

The prompt sent to the model.

Recommended format:

```json
{
  "input": [
    {
      "role":"user",
      "content":"What is AI?"
    }
  ]
}
```

Although plain strings are supported, **chat-format prompts are recommended**, even for non-chat models. :contentReference[oaicite:3]{index=3}

---

### ideal

The expected answer.

Example:

```json
{
  "input":"2+2",
  "ideal":"4"
}
```

or

```json
{
  "ideal":[
    "USA",
    "United States"
  ]
}
```

Multiple acceptable answers are allowed.

---

# 5. Directionally Clear Expected Behavior

The expected output should be **clear and unambiguous**.

Good examples:

```text
Question:
Capital of France?

Expected:
Paris
```

```text
Question:
Translate "Hello" to Spanish.

Expected:
Hola
```

Bad examples:

```text
Give a nice answer.
```

```text
Respond politely.
```

```text
Make it better.
```

These are subjective and difficult to score consistently.

A good eval should make it obvious:

- What the model should do
- What counts as success
- What counts as failure

---

# 6. Versioning Evals

Eval names follow this format:

```text
<eval_name>.<split>.<version>
```

Example:

```text
qa.dev.v0
```

Where:

```
qa        → Eval name
dev       → Dataset split
v0        → Version
```

---

## When to Bump the Version

Increase the version whenever the **meaning of the evaluation changes**, such as:

- Adding/removing test cases
- Changing expected answers
- Modifying scoring criteria
- Changing what "success" means

Example:

```
qa.dev.v0
```

↓

Added 100 harder questions

↓

```
qa.dev.v1
```

Versioning ensures:

- Reproducibility
- Fair score comparisons
- Historical tracking

Running the same model against the same eval version should produce comparable results over time. :contentReference[oaicite:4]{index=4}

---

# Overall Evaluation Pipeline

```text
JSONL Dataset
      │
      ▼
Model
      │
      ▼
Evaluator
      │
      ▼
Metric
(Accuracy, Match, etc.)
```

---

# Best Practices

- Keep **dataset** and **evaluator** separate.
- Store data as **JSONL**.
- One **self-contained test case per line**.
- Write **clear expected behavior** with unambiguous outputs.
- **Version** the eval whenever its meaning changes.
- Prefer **chat-format inputs** over plain strings for future compatibility. :contentReference[oaicite:5]{index=5}

---

# Key Takeaways

- **Eval = Dataset + Evaluator**
- **Dataset** contains test cases; **Evaluator** scores them.
- Use **JSONL** (one JSON object per line).
- Each line should be an **independent, self-contained test case**.
- Expected outputs should be **clear and objectively scorable**.
- **Version evals** whenever you change what they measure.