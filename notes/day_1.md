### Day - 1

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

