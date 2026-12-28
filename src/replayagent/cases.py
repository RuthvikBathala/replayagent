"""Regression cases: turn a real (often failed) run into a reusable test case.

The production-failure -> regression-eval loop: an agent passes its evals,
fails a real customer, and that failure is normally lost. Promoting the run
into a case preserves its input and the *expected* behaviour (which a reviewer
can correct — the failed run's own answer is rarely the right expectation),
so every future replay is checked against it and the fix has to stay fixed.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from replayagent.diff import TrajectoryDiff, diff_trajectories
from replayagent.judges import (
    ExactMatchJudge,
    Judge,
    JudgeResult,
    LLMJudge,
    ToolCallJudge,
    llm_judge_from_env,
)
from replayagent.recorder import load_run
from replayagent.trajectory import Step, StepType, Trajectory

DEFAULT_CASES_DIR = Path(".replayagent") / "cases"


class CaseAssertion(BaseModel):
    """One check on a candidate's final answer.

    The assertion vocabulary follows Promptfoo's (``equals``,
    ``contains``, ``regex``, ``llm-rubric``, ...), so a Promptfoo suite
    can be imported without flattening a ``contains`` check into an
    exact-match expectation it never was. The deterministic types in
    :data:`SUPPORTED_ASSERTION_TYPES` are enforced directly;
    ``llm-rubric`` is enforced through an :class:`LLMJudge` grading
    the answer against the rubric text in ``value`` (``threshold``,
    when set, is the minimum judge score). Anything else — and a
    rubric that cannot be graded, e.g. because no LLM API key is
    configured — fails loudly rather than passing silently.

    ``provider`` is the grading provider pinned by the suite author
    for an ``llm-rubric`` assertion: the raw Promptfoo provider id
    (e.g. ``openai:gpt-4.1`` or
    ``anthropic:messages:claude-sonnet-4-6``), resolved at import
    from the assertion's ``provider``, else the test's
    ``options.provider``, else ``defaultTest.options.provider``.
    It is ``None`` for deterministic assertions and for rubrics with
    no pin (old case files without the field load the same way).
    ``provider_config_present`` records that the pinned provider was
    written in mapping form with a non-empty ``config``: the config
    itself is never stored (it can hold ``apiKey`` / ``apiBaseUrl``
    secrets), and enforcement fails loudly instead of grading
    without it. See :meth:`_check_rubric` for grader precedence.
    """

    type: str
    value: str | list[str] | None = None
    threshold: float | None = None
    provider: str | None = None
    provider_config_present: bool = False

    def check(
        self,
        candidate_answer: str | None,
        *,
        rubric_judge: LLMJudge | None = None,
        task_input: dict[str, Any] | None = None,
    ) -> JudgeResult:
        """Evaluate this assertion against a candidate final answer.

        ``rubric_judge`` supplies the provider/model for an
        ``llm-rubric`` assertion (its own criteria are replaced by
        this assertion's rubric) and overrides the assertion's pinned
        ``provider`` — the equivalent of Promptfoo's ``--grader``.
        Without one, a pinned provider grades the rubric; with
        neither, the provider is picked from ``OPENAI_API_KEY`` /
        ``ANTHROPIC_API_KEY`` in the environment. Deterministic
        assertions ignore both arguments.
        """
        if candidate_answer is None:
            return self._result(False, "candidate has no final answer")
        if self.type == "llm-rubric":
            return self._check_rubric(candidate_answer, rubric_judge, task_input)
        text = candidate_answer
        values = [self.value] if isinstance(self.value, str) else list(self.value or [])
        kind = self.type
        if kind == "equals":
            passed = bool(values) and text.strip() == values[0].strip()
        elif kind == "contains":
            passed = bool(values) and values[0] in text
        elif kind == "icontains":
            passed = bool(values) and values[0].lower() in text.lower()
        elif kind == "not-contains":
            passed = bool(values) and values[0] not in text
        elif kind == "not-icontains":
            passed = bool(values) and values[0].lower() not in text.lower()
        elif kind == "contains-all":
            passed = bool(values) and all(v in text for v in values)
        elif kind == "contains-any":
            passed = bool(values) and any(v in text for v in values)
        elif kind == "icontains-all":
            passed = bool(values) and all(v.lower() in text.lower() for v in values)
        elif kind == "icontains-any":
            passed = bool(values) and any(v.lower() in text.lower() for v in values)
        elif kind == "starts-with":
            passed = bool(values) and text.startswith(values[0])
        elif kind in ("regex", "not-regex"):
            if not values:
                passed = False
            else:
                try:
                    matched = re.search(values[0], text) is not None
                except re.error as exc:
                    return self._result(False, f"invalid regex {values[0]!r}: {exc}")
                passed = matched if kind == "regex" else not matched
        elif kind == "is-json":
            try:
                json.loads(text)
                passed = True
            except (ValueError, TypeError):
                passed = False
        else:
            return self._result(
                False,
                f"unsupported assertion type {kind!r} — not enforced, so not passed",
            )
        return self._result(
            passed,
            f"assertion {kind} {'passed' if passed else 'failed'}"
            + (f" (expected {self.value!r})" if not passed and self.value is not None else ""),
        )

    def _pinned_judge(self, rubric: str) -> LLMJudge | JudgeResult:
        """Build the judge for this assertion's pinned provider.

        Returns a failing :class:`JudgeResult` instead when the pin
        cannot be honoured exactly — an unsupported provider id, or a
        provider whose Promptfoo ``config`` was not imported — so the
        rubric is never silently graded by a different model than the
        suite author chose. Supported ids are ``openai:<model>``,
        ``openai:chat:<model>``, ``openai:responses:<model>``,
        ``anthropic:<model>`` and ``anthropic:messages:<model>``
        (the model may itself contain ``:`` in the three-part forms).
        """
        override_hint = (
            "Grade it explicitly with --llm-provider/--llm-model "
            "(which overrides the pinned grader), or re-import the suite "
            "with a supported grader."
        )
        if self.provider_config_present:
            return self._result(
                False,
                f"llm-rubric assertion pins grading provider {self.provider!r} "
                "with provider config, which replayagent does not import "
                "(config can contain secrets such as apiKey) — not graded "
                f"without it, so not passed. {override_hint}",
            )
        provider_id = (self.provider or "").strip()
        parts = provider_id.split(":")
        vendor = parts[0].lower() if parts else ""
        # Promptfoo sub-provider names: as a second segment they name
        # an API surface, not a model, so "openai:chat" (no model) and
        # "openai:embedding:<model>" are not chat graders.
        sub_providers = {
            "assistant",
            "chat",
            "completion",
            "decisions",
            "embedding",
            "embeddings",
            "image",
            "messages",
            "moderation",
            "realtime",
            "responses",
            "transcription",
            "tts",
        }
        model: str | None = None
        if vendor in ("openai", "anthropic") and len(parts) == 2:
            if parts[1].lower() not in sub_providers:
                model = parts[1]
        elif vendor == "openai" and len(parts) >= 3 and parts[1].lower() in ("chat", "responses"):
            model = ":".join(parts[2:])
        elif vendor == "anthropic" and len(parts) >= 3 and parts[1].lower() == "messages":
            model = ":".join(parts[2:])
        if model is None or not model.strip() or any(c.isspace() for c in model) or "{{" in model:
            return self._result(
                False,
                f"llm-rubric assertion pins unsupported grading provider "
                f"{self.provider!r} — replayagent grades rubrics with OpenAI "
                "(openai:<model>) or Anthropic (anthropic:<model>) only, and "
                f"will not silently grade with a different model. {override_hint}",
            )
        return LLMJudge(criteria=rubric, provider=vendor, model=model.strip())

    def _check_rubric(
        self,
        candidate_answer: str,
        rubric_judge: LLMJudge | None,
        task_input: dict[str, Any] | None,
    ) -> JudgeResult:
        """Grade the rubric. Grader precedence, highest first:

        1. ``rubric_judge`` passed by the caller (the CLI's explicit
           ``--llm-provider`` / ``--llm-model``, Promptfoo's
           ``--grader`` equivalent) — overrides any pin, including an
           unsupported or config-carrying one.
        2. This assertion's pinned ``provider`` (imported from the
           Promptfoo assertion / test / ``defaultTest``).
        3. The environment default (:func:`llm_judge_from_env`).
        """
        rubric = "\n".join(self.value) if isinstance(self.value, list) else (self.value or "")
        if not rubric.strip():
            return self._result(
                False, "llm-rubric assertion has no rubric text — not enforced, so not passed"
            )
        if rubric_judge is not None:
            judge: LLMJudge = rubric_judge
        elif self.provider is not None or self.provider_config_present:
            pinned = self._pinned_judge(rubric)
            if isinstance(pinned, JudgeResult):
                return pinned
            judge = pinned
        else:
            judge = llm_judge_from_env(criteria=rubric)
        try:
            verdict = judge.evaluate_rubric(
                rubric, candidate_answer, task_input=task_input, threshold=self.threshold
            )
        except Exception as exc:  # missing key, provider error, bad verdict: fail closed
            key_name = "OPENAI_API_KEY" if judge.provider == "openai" else "ANTHROPIC_API_KEY"
            return self._result(
                False,
                f"llm-rubric assertion could not be evaluated: {exc} "
                f"Set {key_name} to grade rubric assertions with the "
                f"{judge.provider} provider.",
            )
        return JudgeResult(
            judge=f"assertion:{self.type}",
            passed=verdict.passed,
            score=verdict.score,
            reason=verdict.reason,
            details={
                "type": self.type,
                "value": self.value,
                "pinned_provider": self.provider,
                **verdict.details,
            },
        )

    def _result(self, passed: bool, reason: str) -> JudgeResult:
        return JudgeResult(
            judge=f"assertion:{self.type}",
            passed=passed,
            score=1.0 if passed else 0.0,
            reason=reason,
            details={
                "type": self.type,
                "value": self.value,
                "threshold": self.threshold,
                "provider": self.provider,
                "provider_config_present": self.provider_config_present,
            },
        )


#: Assertion types CaseAssertion enforces deterministically (no LLM).
SUPPORTED_ASSERTION_TYPES = frozenset(
    {
        "equals",
        "contains",
        "icontains",
        "not-contains",
        "not-icontains",
        "contains-all",
        "contains-any",
        "icontains-all",
        "icontains-any",
        "starts-with",
        "regex",
        "not-regex",
        "is-json",
    }
)

#: Assertion types enforced through an LLM judge instead of deterministically.
LLM_ASSERTION_TYPES = frozenset({"llm-rubric"})

#: Every assertion type check_case enforces (deterministic + LLM-graded).
ENFORCEABLE_ASSERTION_TYPES = SUPPORTED_ASSERTION_TYPES | LLM_ASSERTION_TYPES


class RegressionCase(BaseModel):
    """A promoted run: its input plus the behaviour future runs must match."""

    case_id: str
    name: str
    source_run_id: str
    agent_name: str
    model: str
    input: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    expected_final_answer: str | None = None
    expected_tool_calls: list[str] = Field(default_factory=list)
    # Final-answer assertions (e.g. imported from a Promptfoo suite,
    # deterministic or llm-rubric), enforced by check_case in
    # addition to judges.
    assertions: list[CaseAssertion] = Field(default_factory=list)
    # False when the case carries no tool-call expectation at all
    # (e.g. an imported Promptfoo test, which only asserts on the
    # output): a candidate calling tools is then not a regression.
    check_tool_calls: bool = True
    baseline: Trajectory
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)

    def expected_trajectory(self) -> Trajectory:
        """The baseline trajectory with the reviewer's expectations applied.

        If an expected final answer was recorded, it replaces the source
        run's final-answer step (or is appended when the run had none), so
        judges compare candidates against what *should* have happened.
        """
        traj = self.baseline.model_copy(deep=True)
        if self.expected_tool_calls and len(self.expected_tool_calls) == len(
            traj.tool_call_names()
        ):
            # Reviewer corrected *which* tools should have been called (same
            # number of calls): rename call/result steps so diffs and judges
            # compare against the corrected sequence. A different *number*
            # of expected calls is left to the expected_tool_calls check in
            # check_case, which fails any candidate that does not match it.
            calls = iter(self.expected_tool_calls)
            results = iter(self.expected_tool_calls)
            for step in traj.steps:
                if step.type == StepType.TOOL_CALL:
                    step.payload = {**step.payload, "name": next(calls)}
                elif step.type == StepType.TOOL_RESULT:
                    name = next(results, None)
                    if name is not None:
                        step.payload = {**step.payload, "name": name}
        if self.expected_final_answer is not None:
            for step in reversed(traj.steps):
                if step.type == StepType.FINAL_ANSWER:
                    step.payload = {**step.payload, "text": self.expected_final_answer}
                    break
            else:
                traj.steps.append(
                    Step(type=StepType.FINAL_ANSWER, payload={"text": self.expected_final_answer})
                )
        return traj


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "case"


def promote_trajectory(
    traj: Trajectory,
    name: str | None = None,
    reason: str = "",
    expected_final_answer: str | None = None,
    expected_tool_calls: list[str] | None = None,
    cases_dir: Path | str | None = None,
    case_id: str | None = None,
    overwrite: bool = False,
) -> RegressionCase:
    """Promote a trajectory into a regression case and save it.

    Expectations default to the run itself (its final answer and tool-call
    sequence); pass overrides when the run *failed* and a reviewer knows what
    it should have done instead.
    """
    resolved_id = case_id or uuid.uuid4().hex[:12]
    case = RegressionCase(
        case_id=resolved_id,
        name=name or f"{traj.agent_name}-{traj.run_id}",
        source_run_id=traj.run_id,
        agent_name=traj.agent_name,
        model=traj.model,
        input=dict(traj.input),
        reason=reason,
        expected_final_answer=(
            expected_final_answer if expected_final_answer is not None else traj.final_answer()
        ),
        expected_tool_calls=(
            list(expected_tool_calls) if expected_tool_calls is not None else traj.tool_call_names()
        ),
        baseline=traj,
    )
    save_case(case, cases_dir=cases_dir, overwrite=overwrite)
    return case


def promote_run(
    run_id: str,
    store_dir: Path | str | None = None,
    **kwargs: Any,
) -> RegressionCase:
    """Load a recorded run by id and promote it (see :func:`promote_trajectory`)."""
    return promote_trajectory(load_run(run_id, store_dir), **kwargs)


def save_case(
    case: RegressionCase, cases_dir: Path | str | None = None, overwrite: bool = False
) -> Path:
    """Persist a case as one JSON file under the cases directory."""
    dest_dir = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    dest = dest_dir / f"{_slugify(case.name)}--{case.case_id}.json"
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Regression case already exists: {dest}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest.write_text(case.model_dump_json(indent=2), encoding="utf-8")
    return dest


def _case_path(case_id: str, cases_dir: Path | str | None) -> Path:
    dest_dir = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    matches = sorted(dest_dir.glob(f"*--{case_id}.json")) if dest_dir.exists() else []
    if not matches:
        raise FileNotFoundError(f"No regression case {case_id!r} in {dest_dir}")
    return matches[0]


def load_case(case_id: str, cases_dir: Path | str | None = None) -> RegressionCase:
    """Load a regression case by its case id."""
    return RegressionCase.model_validate_json(
        _case_path(case_id, cases_dir).read_text(encoding="utf-8")
    )


def list_cases(cases_dir: Path | str | None = None) -> list[RegressionCase]:
    """Load every regression case, newest first."""
    dest_dir = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    if not dest_dir.exists():
        return []
    cases: list[RegressionCase] = []
    for path in sorted(dest_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            cases.append(RegressionCase.model_validate_json(path.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return cases


def _legacy_rubric_assertions(case: RegressionCase) -> list[CaseAssertion]:
    """Rubric assertions from cases imported before llm-rubric was enforced.

    Those imports recorded ``llm-rubric`` in
    ``metadata["promptfoo_skipped_assertions"]`` instead of
    ``case.assertions``; enforcing them here means old cases gain the
    check without a re-import. (Their threshold was not recorded, so
    the judge's PASS/FAIL decides.) Other skipped types stay skipped,
    as they were reported at import.
    """
    existing = {(a.type, str(a.value)) for a in case.assertions}
    legacy: list[CaseAssertion] = []
    for entry in case.metadata.get("promptfoo_skipped_assertions") or []:
        if not isinstance(entry, dict) or entry.get("type") != "llm-rubric":
            continue
        value = entry.get("value")
        if ("llm-rubric", str(value)) in existing:
            continue
        legacy.append(
            CaseAssertion(type="llm-rubric", value=value if isinstance(value, str) else None)
        )
    return legacy


def check_case(
    case: RegressionCase,
    candidate: Trajectory,
    judges: list[Judge] | None = None,
    rubric_judge: LLMJudge | None = None,
) -> TrajectoryDiff:
    """Check a candidate trajectory against a case's expected behaviour.

    Defaults to exact final-answer + strict tool-call judges, matching the
    default ``replayagent eval`` judges — except for an assertion-only
    case (imported assertions, no expected answer, no tool expectation),
    where the assertions are the whole check: forcing exact-match there
    would fail a candidate that satisfies a ``contains`` assertion with
    a longer answer, which is not what the case ever required.

    ``llm-rubric`` assertions are always enforced, whatever ``judges``
    says: each is graded by ``rubric_judge`` when given (provider/model
    only; the rubric text replaces its criteria — this overrides a
    pinned grader), else by the assertion's pinned ``provider`` when
    it has one, else by a judge built from ``OPENAI_API_KEY`` /
    ``ANTHROPIC_API_KEY``. With no key available — or a pin replayagent
    cannot honour — the assertion fails with that reason instead of
    passing or grading with a different model.
    """
    assertions = [*case.assertions, *_legacy_rubric_assertions(case)]
    if judges is None:
        assertion_only = (
            bool(assertions)
            and case.expected_final_answer is None
            and not case.expected_tool_calls
        )
        judges = [] if assertion_only else [ExactMatchJudge(), ToolCallJudge()]
    diff = diff_trajectories(case.expected_trajectory(), candidate, judges=judges)
    for assertion in assertions:
        diff.judge_results.append(
            assertion.check(
                candidate.final_answer(), rubric_judge=rubric_judge, task_input=case.input
            )
        )
    if not case.check_tool_calls and not any(j.judge == "tool_calls" for j in diff.judge_results):
        # No tool-call expectation: say so in the report and let this
        # verdict own the tool sequence, so the diff's added/removed
        # backstop does not fail a candidate for calling tools the
        # case never forbade.
        diff.judge_results.append(
            JudgeResult(
                judge="tool_calls",
                passed=True,
                score=1.0,
                reason="no tool-call expectation on this case — tool calls not checked",
                details={"actual": candidate.tool_call_names()},
            )
        )
    if case.expected_tool_calls:
        # The case's expected tool sequence is authoritative: it may have
        # been corrected by a reviewer and differ from the source run's.
        actual = candidate.tool_call_names()
        passed = actual == case.expected_tool_calls
        diff.judge_results.append(
            JudgeResult(
                judge="expected_tool_calls",
                passed=passed,
                score=1.0 if passed else 0.0,
                reason=(
                    "candidate tool calls match the case expectation"
                    if passed
                    else f"expected tool calls {case.expected_tool_calls}, got {actual}"
                ),
                details={"expected": case.expected_tool_calls, "actual": actual},
            )
        )
    return diff
