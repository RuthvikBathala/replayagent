"""Import a Promptfoo suite as replayagent regression cases.

OpenAI shut down its hosted Evals product on 2026-11-30 and points
migrants at Promptfoo, so a growing number of eval suites live in
``promptfooconfig.yaml``: a list of tests, each with ``vars`` (the
inputs) and ``assert`` entries (``equals``, ``contains``,
``llm-rubric``, ...) checked against the model's output.

This importer turns each such test into a regression case: ``vars``
become the case input and the assertions become
:class:`~replayagent.cases.CaseAssertion` checks that ``check_case``
enforces with their original meaning — a ``contains`` assertion stays
a contains check, it is not flattened into an exact-match expectation,
and an ``llm-rubric`` assertion (rubric text plus its ``threshold``,
when set) is graded by the LLM judge against the candidate's answer
when the case is checked (that needs ``OPENAI_API_KEY`` or
``ANTHROPIC_API_KEY`` at check time; without one the assertion fails
loudly instead of passing).

Assertions replayagent cannot enforce (``similar``, ``javascript``,
``python``, ...) are never silently dropped: they are reported in the
import result and recorded in the case metadata. A test whose
assertions are *all* unenforceable (or which has none) is skipped and
reported instead of becoming a case that would pass any candidate — a
false green is worse than no case. A rubric-only test does import:
the rubric is its enforced check.

Import is idempotent: a case's id is a hash of its test definition, so
re-importing the same config reports the cases as already present
instead of duplicating them (pass ``overwrite=True`` to refresh).

External test files (``tests: file://tests.yaml``) are resolved
relative to the config file. CSV/XLSX test files and Python test
generators are not supported — the importer never executes code from
an imported config.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from replayagent.cases import (
    DEFAULT_CASES_DIR,
    ENFORCEABLE_ASSERTION_TYPES,
    CaseAssertion,
    RegressionCase,
    save_case,
)
from replayagent.trajectory import Step, StepType, Trajectory


class PromptfooImportError(ValueError):
    """The Promptfoo config could not be imported (bad shape/unsupported)."""


@dataclass
class SkippedAssertion:
    """An assertion replayagent cannot enforce, kept visible, not dropped."""

    test_name: str
    type: str
    value: Any = None
    reason: str = ""


@dataclass
class SkippedTest:
    """A test that produced no case, with the reason why."""

    test_name: str
    reason: str


@dataclass
class PromptfooImportResult:
    """Outcome of an import: what landed, what was already there, what didn't."""

    imported: list[RegressionCase] = field(default_factory=list)
    existing: list[RegressionCase] = field(default_factory=list)
    skipped_tests: list[SkippedTest] = field(default_factory=list)
    skipped_assertions: list[SkippedAssertion] = field(default_factory=list)


def _load_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise PromptfooImportError(f"Promptfoo config not found: {path}") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PromptfooImportError(f"cannot parse {path} as YAML/JSON: {exc}") from exc


def _resolve_tests(raw: Any, base_dir: Path) -> list[dict[str, Any]]:
    """Flatten a Promptfoo ``tests`` value into a list of test dicts."""
    if raw is None:
        raise PromptfooImportError("config has no 'tests' — nothing to import")
    if isinstance(raw, str):
        return _resolve_tests(_load_external_tests(raw, base_dir), base_dir)
    if not isinstance(raw, list):
        raise PromptfooImportError(
            f"'tests' must be a list or a file:// reference, got {type(raw).__name__}"
        )
    tests: list[dict[str, Any]] = []
    for entry in raw:
        if isinstance(entry, str):
            tests.extend(_resolve_tests(_load_external_tests(entry, base_dir), base_dir))
        elif isinstance(entry, dict):
            tests.append(entry)
        else:
            raise PromptfooImportError(
                f"each test must be a mapping or file:// reference, got {entry!r}"
            )
    return tests


def _load_external_tests(ref: str, base_dir: Path) -> Any:
    if not ref.startswith("file://"):
        raise PromptfooImportError(
            f"unsupported tests reference {ref!r}: only inline tests and "
            "file://<tests.yaml|tests.json> are supported"
        )
    rel = ref[len("file://") :].split("#", 1)[0]
    path = (base_dir / rel).resolve()
    if path.suffix.lower() in (".csv", ".xlsx", ".xls"):
        raise PromptfooImportError(
            f"CSV/XLSX test files are not supported ({rel}); convert the tests to YAML/JSON first"
        )
    if path.suffix.lower() == ".py":
        raise PromptfooImportError(
            f"Python test generators are not supported ({rel}); "
            "the importer never executes code from an imported config"
        )
    data = _load_yaml(path)
    if isinstance(data, dict) and "tests" in data:
        return data["tests"]
    return data


def _assertion_value(raw: Any) -> str | list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return [str(v) for v in raw]
    if isinstance(raw, (str, int, float, bool)):
        return str(raw)
    return json.dumps(raw, sort_keys=True, default=str)


def _case_id(test_key: dict[str, Any]) -> str:
    canonical = json.dumps(test_key, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _provider_label(config: dict[str, Any]) -> str:
    providers = config.get("providers")
    if isinstance(providers, list) and providers:
        first = providers[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict) and isinstance(first.get("id"), str):
            return first["id"]
    return "promptfoo"


def import_promptfoo_config(
    config_path: Path | str,
    cases_dir: Path | str | None = None,
    agent_name: str = "promptfoo-import",
    overwrite: bool = False,
) -> PromptfooImportResult:
    """Import every enforceable test in a Promptfoo config as a case.

    ``defaultTest`` vars/assertions/metadata are merged into each test
    (the test's own values win; default assertions run first, matching
    Promptfoo). Returns a :class:`PromptfooImportResult` — check its
    ``skipped_tests`` / ``skipped_assertions`` for anything that did
    not become an enforced check.
    """
    path = Path(config_path)
    data = _load_yaml(path)
    if isinstance(data, list):
        config: dict[str, Any] = {"tests": data}
    elif isinstance(data, dict):
        config = data
    else:
        raise PromptfooImportError(
            f"{path} must contain a Promptfoo config mapping (or a bare tests list)"
        )

    default_test = config.get("defaultTest") or {}
    if not isinstance(default_test, dict):
        raise PromptfooImportError("'defaultTest' must be a mapping")
    tests = _resolve_tests(config.get("tests"), path.resolve().parent)
    if not tests:
        raise PromptfooImportError("config contains no tests — nothing to import")

    dest_dir = Path(cases_dir) if cases_dir is not None else DEFAULT_CASES_DIR
    result = PromptfooImportResult()
    model = _provider_label(config)

    for index, test in enumerate(tests):
        name = str(test.get("description") or f"promptfoo-test-{index + 1}")
        vars_ = {**(default_test.get("vars") or {}), **(test.get("vars") or {})}
        if not isinstance(vars_, dict):
            raise PromptfooImportError(f"test {name!r}: 'vars' must be a mapping")
        raw_asserts = [*(default_test.get("assert") or []), *(test.get("assert") or [])]

        assertions: list[CaseAssertion] = []
        skipped: list[SkippedAssertion] = []
        for raw in raw_asserts:
            if not isinstance(raw, dict) or "type" not in raw:
                skipped.append(SkippedAssertion(name, str(raw), None, "assertion has no 'type'"))
                continue
            kind = str(raw["type"])
            if kind == "llm-rubric" and not str(raw.get("value") or "").strip():
                skipped.append(
                    SkippedAssertion(
                        name, kind, raw.get("value"), "llm-rubric assertion has no rubric text"
                    )
                )
            elif kind in ENFORCEABLE_ASSERTION_TYPES:
                threshold = raw.get("threshold")
                assertions.append(
                    CaseAssertion(
                        type=kind,
                        value=_assertion_value(raw.get("value")),
                        threshold=float(threshold) if threshold is not None else None,
                    )
                )
            else:
                skipped.append(
                    SkippedAssertion(
                        name,
                        kind,
                        raw.get("value"),
                        "not enforceable by replayagent "
                        "(needs code execution or an unsupported grader)",
                    )
                )
        result.skipped_assertions.extend(skipped)

        if not assertions:
            result.skipped_tests.append(
                SkippedTest(
                    name,
                    "no enforceable assertions — importing it would create a "
                    "case that passes any candidate",
                )
            )
            continue

        equals_values = [
            a.value for a in assertions if a.type == "equals" and isinstance(a.value, str)
        ]
        expected_answer = equals_values[0] if equals_values else None
        metadata: dict[str, Any] = {
            **(default_test.get("metadata") or {}),
            **(test.get("metadata") or {}),
            "source": "promptfoo",
            "promptfoo_config": str(path),
            "promptfoo_test_index": index,
        }
        if skipped:
            metadata["promptfoo_skipped_assertions"] = [
                {"type": s.type, "value": s.value, "reason": s.reason} for s in skipped
            ]

        case_id = _case_id(
            {"name": name, "vars": vars_, "assert": raw_asserts, "agent": agent_name}
        )
        baseline_steps = (
            [Step(type=StepType.FINAL_ANSWER, payload={"text": expected_answer})]
            if expected_answer is not None
            else []
        )
        case = RegressionCase(
            case_id=case_id,
            name=name,
            source_run_id=f"promptfoo:{case_id}",
            agent_name=agent_name,
            model=model,
            input=dict(vars_),
            reason=f"Imported from Promptfoo config {path.name}",
            expected_final_answer=expected_answer,
            assertions=assertions,
            # Promptfoo asserts on output only; it says nothing about
            # which tools the agent may call to produce it.
            check_tool_calls=False,
            baseline=Trajectory(
                run_id=f"promptfoo:{case_id}",
                agent_name=agent_name,
                model=model,
                input=dict(vars_),
                steps=baseline_steps,
                metadata={"source": "promptfoo"},
            ),
            metadata=metadata,
        )

        existing_paths = sorted(dest_dir.glob(f"*--{case_id}.json")) if dest_dir.exists() else []
        if existing_paths and not overwrite:
            result.existing.append(case)
            continue
        for old in existing_paths:
            old.unlink()
        save_case(case, cases_dir=dest_dir, overwrite=True)
        result.imported.append(case)

    return result
