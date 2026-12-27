"""Assertion helpers for using replayagent inside a test suite.

These helpers have no pytest dependency: they raise :class:`AgentRegression`
(an ``AssertionError``), so they work under pytest, unittest or plain
scripts. The pytest plugin (``replayagent.pytest_plugin``) builds the
``agent_snapshot`` fixture on top of them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from replayagent.cases import RegressionCase, check_case, load_case
from replayagent.diff import TrajectoryDiff, diff_trajectories
from replayagent.judges import Judge, ToolCallJudge, get_judge
from replayagent.trajectory import Trajectory

JudgeSpec = str | Judge

DEFAULT_JUDGES: tuple[str, ...] = ("exact", "tools")


class AgentRegression(AssertionError):
    """Raised when a candidate trajectory regresses against its baseline."""

    def __init__(self, message: str, diff: TrajectoryDiff) -> None:
        super().__init__(message)
        self.diff = diff


def build_judges(
    judges: Sequence[JudgeSpec] = DEFAULT_JUDGES,
    *,
    tools_mode: str = "strict",
    check_arguments: bool = False,
) -> list[Judge]:
    """Turn judge names (``"exact"``, ``"tools"``, ...) or instances into judges.

    ``tools_mode`` and ``check_arguments`` apply to the ``"tools"`` judge
    when it is given by name; judge instances are used as they are.
    """
    if tools_mode not in ToolCallJudge._MODES:
        raise ValueError(
            f"tools_mode must be one of {', '.join(ToolCallJudge._MODES)}, got {tools_mode!r}"
        )
    built: list[Judge] = []
    for spec in judges:
        if isinstance(spec, Judge):
            built.append(spec)
        elif spec == "tools":
            built.append(ToolCallJudge(mode=tools_mode, check_arguments=check_arguments))
        else:
            built.append(get_judge(spec))
    return built


def format_regression(diff: TrajectoryDiff) -> str:
    """Render a regression as a short, readable test-failure message."""
    if diff.baseline_run_id == diff.candidate_run_id:
        header = f"agent regression in {diff.baseline_run_id}"
    else:
        header = f"agent regression: {diff.baseline_run_id} -> {diff.candidate_run_id}"
    lines = [header]
    failed = [j for j in diff.judge_results if not j.passed]
    for result in failed:
        reason = f": {result.reason}" if result.reason else ""
        lines.append(f"  FAIL {result.judge}{reason}")
    if not failed:
        if diff.added_tool_calls:
            lines.append(f"  tool calls added: {', '.join(diff.added_tool_calls)}")
        if diff.removed_tool_calls:
            lines.append(f"  tool calls removed: {', '.join(diff.removed_tool_calls)}")
    if diff.step_changes:
        lines.append(f"  step changes ({diff.steps_changed}):")
        for change in diff.step_changes[:10]:
            lines.append(f"    - {change.summary}")
        if diff.steps_changed > 10:
            lines.append(f"    ... and {diff.steps_changed - 10} more")
    return "\n".join(lines)


def assert_no_regression(
    baseline: Trajectory,
    candidate: Trajectory,
    *,
    judges: Sequence[JudgeSpec] = DEFAULT_JUDGES,
    tools_mode: str = "strict",
    check_arguments: bool = False,
) -> TrajectoryDiff:
    """Fail with :class:`AgentRegression` if ``candidate`` regresses against ``baseline``.

    Uses the same verdict as ``replayagent eval``: any failed judge, or a
    changed tool-call sequence when no tool-call judge ran. Returns the
    diff when there is no regression, so a test can make further checks.
    """
    diff = diff_trajectories(
        baseline,
        candidate,
        judges=build_judges(judges, tools_mode=tools_mode, check_arguments=check_arguments),
    )
    if diff.is_regression:
        raise AgentRegression(format_regression(diff), diff)
    return diff


def assert_matches_case(
    case: RegressionCase | str,
    candidate: Trajectory,
    *,
    cases_dir: Path | str | None = None,
    judges: Sequence[JudgeSpec] | None = None,
) -> TrajectoryDiff:
    """Fail with :class:`AgentRegression` if ``candidate`` fails a regression case.

    ``case`` is a :class:`RegressionCase` or a case id under ``cases_dir``
    (default ``.replayagent/cases``). Judges default to the case's own
    defaults, exactly as ``replayagent eval-case`` checks it.
    """
    if isinstance(case, str):
        case = load_case(case, cases_dir=cases_dir)
    built = build_judges(judges) if judges is not None else None
    diff = check_case(case, candidate, judges=built)
    if diff.is_regression:
        raise AgentRegression(format_regression(diff), diff)
    return diff
