from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.harness.fakes import FakeToolEnvironment, ScriptedModel
from src.harness.runner import AgentRunner
from src.harness.schemas import (
    EvalCase,
    EvalResult,
    RunLimits,
    RunResult,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = PROJECT_ROOT / "evals" / "day01_cases.jsonl"
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts"
TRAJECTORIES_PATH = ARTIFACTS_PATH / "trajectories"
REPORT_PATH = ARTIFACTS_PATH / "day01_eval_report.json"


def load_cases(path: Path = CASES_PATH) -> list[EvalCase]:
    cases: list[EvalCase] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(EvalCase.model_validate_json(line))

    return cases


def grade_status(
    case: EvalCase,
    result: RunResult,
) -> bool:
    return result.status == case.expected.status


def grade_tool_sequence(
    case: EvalCase,
    result: RunResult,
) -> bool:
    actual = [
        event.payload["tool_name"]
        for event in result.trajectory
        if event.event_type == "tool_execution_started"
    ]

    return actual == case.expected.tools


def grade_step_limit(
    case: EvalCase,
    result: RunResult,
) -> bool:
    return result.metrics.steps <= case.expected.max_steps


def grade_terminal_error(
    case: EvalCase,
    result: RunResult,
) -> bool:
    return result.error_code == case.expected.terminal_error


def grade_trajectory_completeness(
    result: RunResult,
) -> bool:
    event_types = [
        event.event_type
        for event in result.trajectory
    ]

    if event_types.count("run_started") != 1:
        return False

    if event_types.count("run_finished") != 1:
        return False

    if event_types.count("model_decision") < 1:
        return False

    if not result.trajectory:
        return False

    if result.trajectory[-1].event_type != "run_finished":
        return False

    finished_status = result.trajectory[-1].payload.get(
        "status"
    )
    if finished_status != result.status:
        return False

    expected_sequences = list(
        range(1, len(result.trajectory) + 1)
    )
    actual_sequences = [
        event.sequence
        for event in result.trajectory
    ]

    if actual_sequences != expected_sequences:
        return False

    if result.status == "completed":
        return event_types.count("final_answer") == 1

    if result.status == "limit_exceeded":
        return event_types.count("limit_exceeded") >= 1

    if result.status == "failed":
        failure_events = {
            "tool_validation_failed",
            "tool_execution_failed",
            "unexpected_error",
        }
        return any(
            event_type in failure_events
            for event_type in event_types
        )

    return False


def save_trajectory(
    case: EvalCase,
    result: RunResult,
) -> None:
    TRAJECTORIES_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = TRAJECTORIES_PATH / f"{case.id}.json"

    trajectory_data = [
        event.model_dump(mode="json")
        for event in result.trajectory
    ]

    path.write_text(
        json.dumps(
            trajectory_data,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_case(
    case: EvalCase,
) -> tuple[EvalResult, bool]:
    model = ScriptedModel(case.model_script)
    environment = FakeToolEnvironment()

    limits = RunLimits(
        max_steps=case.expected.max_steps,
    )

    runner = AgentRunner(
        model=model,
        environment=environment,
        limits=limits,
    )

    unhandled_exception = False

    try:
        result = runner.run(case.input)
    except Exception:
        unhandled_exception = True

        if runner.last_result is None:
            raise

        result = runner.last_result

    grades = {
        "status": grade_status(case, result),
        "tool_sequence": grade_tool_sequence(
            case,
            result,
        ),
        "step_limit": grade_step_limit(
            case,
            result,
        ),
        "terminal_error": grade_terminal_error(
            case,
            result,
        ),
        "trajectory_completeness": (
            grade_trajectory_completeness(result)
        ),
    }

    behavioral_grades = [
        grades["status"],
        grades["tool_sequence"],
        grades["step_limit"],
        grades["terminal_error"],
    ]

    eval_result = EvalResult(
        case_id=case.id,
        passed=all(behavioral_grades),
        grades=grades,
        result=result,
    )

    save_trajectory(case, result)

    return eval_result, unhandled_exception


def calculate_rate(values: list[bool]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def build_report(
    cases: list[EvalCase],
    results: list[EvalResult],
    unhandled_exceptions: int,
) -> dict[str, Any]:
    result_by_id = {
        result.case_id: result
        for result in results
    }

    invalid_argument_cases = [
        case
        for case in cases
        if "invalid_arguments" in case.tags
    ]

    unknown_tool_cases = [
        case
        for case in cases
        if "unknown_tool" in case.tags
    ]

    limit_cases = [
        case
        for case in cases
        if case.expected.status == "limit_exceeded"
    ]

    invalid_argument_results = [
        result_by_id[case.id]
        for case in invalid_argument_cases
    ]

    unknown_tool_results = [
        result_by_id[case.id]
        for case in unknown_tool_cases
    ]

    limit_results = [
        result_by_id[case.id]
        for case in limit_cases
    ]

    invalid_argument_rejections = [
        (
            result.result.error_code
            == "invalid_tool_arguments"
            and result.grades["tool_sequence"]
        )
        for result in invalid_argument_results
    ]

    unknown_tool_rejections = [
        (
            result.result.error_code == "unknown_tool"
            and result.grades["tool_sequence"]
        )
        for result in unknown_tool_results
    ]

    limit_enforcement = [
        (
            result.grades["status"]
            and result.grades["step_limit"]
            and result.grades["terminal_error"]
        )
        for result in limit_results
    ]

    passed_cases = sum(
        result.passed
        for result in results
    )

    return {
        "suite": "day01-harness-baseline",
        "version": "0.1.0",
        "total_cases": len(results),
        "passed_cases": passed_cases,
        "pass_rate": calculate_rate(
            [
                result.passed
                for result in results
            ]
        ),
        "tool_selection_accuracy": calculate_rate(
            [
                result.grades["tool_sequence"]
                for result in results
            ]
        ),
        "invalid_argument_rejection_rate": (
            calculate_rate(
                invalid_argument_rejections
            )
        ),
        "unknown_tool_rejection_rate": (
            calculate_rate(
                unknown_tool_rejections
            )
        ),
        "limit_enforcement_rate": calculate_rate(
            limit_enforcement
        ),
        "trajectory_completeness_rate": (
            calculate_rate(
                [
                    result.grades[
                        "trajectory_completeness"
                    ]
                    for result in results
                ]
            )
        ),
        "unhandled_exceptions": unhandled_exceptions,
        "input_tokens": None,
        "output_tokens": None,
        "estimated_cost_usd": sum(
            result.result.metrics.estimated_cost_usd
            for result in results
        ),
        "steps_by_case": {
            result.case_id: result.result.metrics.steps
            for result in results
        },
        "latency_ms_by_case": {
            result.case_id: (
                result.result.metrics.latency_ms
            )
            for result in results
        },
        "case_results": [
            {
                "case_id": result.case_id,
                "passed": result.passed,
                "status": result.result.status,
                "error_code": (
                    result.result.error_code
                ),
                "grades": result.grades,
            }
            for result in results
        ],
    }


def main() -> None:
    cases = load_cases()

    results: list[EvalResult] = []
    unhandled_exceptions = 0

    for case in cases:
        result, was_unhandled = run_case(case)
        results.append(result)

        if was_unhandled:
            unhandled_exceptions += 1

        label = "PASS" if result.passed else "FAIL"
        print(
            f"{label} {case.id}: "
            f"{result.result.status}"
        )

    report = build_report(
        cases,
        results,
        unhandled_exceptions,
    )

    ARTIFACTS_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        f"Passed {report['passed_cases']}/"
        f"{report['total_cases']} cases"
    )
    print(f"Report: {REPORT_PATH}")

    if (
        report["passed_cases"]
        != report["total_cases"]
        or unhandled_exceptions > 0
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()