"""Promptfoo import: suites become regression cases with assertions intact."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from replayagent import check_case, import_promptfoo_config, list_cases, load_case
from replayagent.cases import CaseAssertion
from replayagent.cli import app
from replayagent.judges import JudgeResult, LLMJudge
from replayagent.promptfoo_import import PromptfooImportError
from replayagent.recorder import Recorder, save_trajectory

CONFIG = """
prompts:
  - "Answer: {{question}}"
providers:
  - openai:gpt-4o-mini
defaultTest:
  assert:
    - type: not-contains
      value: "As an AI"
tests:
  - description: capital of France
    vars:
      question: "What is the capital of France?"
    assert:
      - type: contains
        value: Paris
      - type: llm-rubric
        value: "Answer is geographically accurate"
        threshold: 0.7
      - type: similar
        value: "Paris is the capital of France"
        threshold: 0.8
  - description: arithmetic
    vars:
      question: "What is 2 + 2?"
    assert:
      - type: equals
        value: "4"
  - description: rubric only
    vars:
      question: "Write a poem"
    assert:
      - type: llm-rubric
        value: "Contains poetic language"
"""


@pytest.fixture()
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "promptfooconfig.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


@pytest.fixture()
def cases_dir(tmp_path: Path) -> Path:
    return tmp_path / "cases"


def candidate(answer: str, tools: tuple[str, ...] = ("search",)):
    rec = Recorder("cand", model="m", input={"question": "q"}, run_id="cand1", autosave=False)
    for tool in tools:
        rec.tool_call(name=tool, arguments={})
        rec.tool_result(name=tool, result={"ok": True})
    rec.final_answer(answer)
    return rec.trajectory


class FakeRubricJudge(LLMJudge):
    """LLMJudge stand-in: fixed rubric verdict, no network, no API key."""

    def __init__(self, passed: bool = True, score: float = 0.9) -> None:
        super().__init__()
        self._passed = passed
        self._score = score
        self.seen_rubrics: list[str] = []

    def evaluate_rubric(self, rubric, candidate_answer, *, task_input=None, threshold=None):
        self.seen_rubrics.append(rubric)
        return JudgeResult(
            judge=self.name,
            passed=self._passed,
            score=self._score,
            reason="fake rubric verdict",
            details={"rubric": rubric, "threshold": threshold},
        )


def fake_openai_module(line: str, seen: list | None = None):
    """Fake openai module whose chat.completions returns `line`."""

    import types

    class _Msg:
        content = line

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs):
            if seen is not None:
                seen.append(kwargs.get("messages", []))
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    mod = types.ModuleType("openai")
    mod.OpenAI = lambda: _Client()
    return mod


def test_import_maps_vars_and_assertions(config_path: Path, cases_dir: Path):
    result = import_promptfoo_config(config_path, cases_dir=cases_dir)
    assert len(result.imported) == 3
    assert len(list_cases(cases_dir)) == 3

    capital = next(c for c in result.imported if c.name == "capital of France")
    assert capital.input == {"question": "What is the capital of France?"}
    assert capital.model == "openai:gpt-4o-mini"
    # defaultTest assertion merged in, contains kept as contains (not
    # flattened into an exact-match expectation), and llm-rubric kept
    # as a real assertion carrying its rubric text and threshold.
    assert [a.type for a in capital.assertions] == ["not-contains", "contains", "llm-rubric"]
    rubric = capital.assertions[-1]
    assert rubric.value == "Answer is geographically accurate"
    assert rubric.threshold == 0.7
    assert capital.expected_final_answer is None
    assert capital.check_tool_calls is False

    arithmetic = next(c for c in result.imported if c.name == "arithmetic")
    assert arithmetic.expected_final_answer == "4"


def test_unenforceable_assertions_reported_not_dropped(config_path: Path, cases_dir: Path):
    result = import_promptfoo_config(config_path, cases_dir=cases_dir)
    skipped = {(s.test_name, s.type) for s in result.skipped_assertions}
    # llm-rubric is enforceable now; similar still is not, and is
    # reported + recorded in metadata rather than silently dropped.
    assert ("capital of France", "similar") in skipped
    assert not any(kind == "llm-rubric" for _, kind in skipped)
    assert result.skipped_tests == []
    rubric = next(c for c in result.imported if c.name == "rubric only")
    assert [a.type for a in rubric.assertions] == ["not-contains", "llm-rubric"]
    assert rubric.assertions[-1].value == "Contains poetic language"
    assert "promptfoo_skipped_assertions" not in rubric.metadata
    capital = next(c for c in result.imported if c.name == "capital of France")
    assert capital.metadata["promptfoo_skipped_assertions"][0]["type"] == "similar"


def test_import_is_idempotent(config_path: Path, cases_dir: Path):
    first = import_promptfoo_config(config_path, cases_dir=cases_dir)
    second = import_promptfoo_config(config_path, cases_dir=cases_dir)
    assert len(first.imported) == 3
    assert second.imported == []
    assert len(second.existing) == 3
    assert len(list_cases(cases_dir)) == 3
    # overwrite refreshes in place, still no duplicates.
    third = import_promptfoo_config(config_path, cases_dir=cases_dir, overwrite=True)
    assert len(third.imported) == 3
    assert len(list_cases(cases_dir)) == 3


def test_contains_case_passes_longer_answer_with_tool_calls(config_path: Path, cases_dir: Path):
    result = import_promptfoo_config(config_path, cases_dir=cases_dir)
    capital = next(c for c in result.imported if c.name == "capital of France")
    loaded = load_case(capital.case_id, cases_dir)
    judge = FakeRubricJudge(passed=True)
    # Longer than "Paris" and the candidate called a tool: Promptfoo's
    # contains assertion allows both, so this is not a regression.
    diff = check_case(loaded, candidate("The capital of France is Paris."), rubric_judge=judge)
    assert not diff.is_regression
    assert judge.seen_rubrics == ["Answer is geographically accurate"]
    # Wrong answer and the forbidden phrase both fail.
    assert check_case(
        loaded, candidate("The capital is London."), rubric_judge=FakeRubricJudge()
    ).is_regression
    assert check_case(
        loaded, candidate("As an AI, Paris."), rubric_judge=FakeRubricJudge()
    ).is_regression


def test_external_tests_file(tmp_path: Path, cases_dir: Path):
    (tmp_path / "tests.yaml").write_text(
        "- vars: {question: 'hi'}\n  assert: [{type: contains, value: hello}]\n",
        encoding="utf-8",
    )
    config = tmp_path / "promptfooconfig.yaml"
    config.write_text("tests: file://tests.yaml\n", encoding="utf-8")
    result = import_promptfoo_config(config, cases_dir=cases_dir)
    assert len(result.imported) == 1
    assert result.imported[0].input == {"question": "hi"}


def test_csv_and_python_tests_rejected(tmp_path: Path, cases_dir: Path):
    for ref in ("file://tests.csv", "file://generate_tests.py:create_tests"):
        config = tmp_path / "promptfooconfig.yaml"
        config.write_text(f"tests: {ref}\n", encoding="utf-8")
        with pytest.raises(PromptfooImportError):
            import_promptfoo_config(config, cases_dir=cases_dir)


def test_missing_and_testless_configs_raise(tmp_path: Path, cases_dir: Path):
    with pytest.raises(PromptfooImportError):
        import_promptfoo_config(tmp_path / "nope.yaml", cases_dir=cases_dir)
    config = tmp_path / "promptfooconfig.yaml"
    config.write_text("prompts: ['hi']\n", encoding="utf-8")
    with pytest.raises(PromptfooImportError, match="no 'tests'"):
        import_promptfoo_config(config, cases_dir=cases_dir)


@pytest.mark.parametrize(
    ("assertion", "answer", "passed"),
    [
        (CaseAssertion(type="equals", value="4"), "4", True),
        (CaseAssertion(type="equals", value="4"), "four", False),
        (CaseAssertion(type="icontains", value="paris"), "PARIS!", True),
        (CaseAssertion(type="contains-all", value=["a", "b"]), "a and b", True),
        (CaseAssertion(type="contains-any", value=["x", "b"]), "a and b", True),
        (CaseAssertion(type="regex", value=r"\b\d+\b"), "answer 42", True),
        (CaseAssertion(type="not-regex", value=r"\b\d+\b"), "no digits", True),
        (CaseAssertion(type="starts-with", value="The"), "The answer", True),
        (CaseAssertion(type="is-json"), '{"ok": true}', True),
        (CaseAssertion(type="is-json"), "not json", False),
        # Unsupported types fail loudly rather than passing silently.
        (CaseAssertion(type="similar", value="good"), "anything", False),
    ],
)
def test_case_assertion_semantics(assertion: CaseAssertion, answer: str, passed: bool):
    assert assertion.check(answer).passed is passed
    assert assertion.check(None).passed is False


def test_cli_import_and_eval_case(
    config_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cases = tmp_path / "cases"
    store = tmp_path / "runs"
    store.mkdir()
    runner = CliRunner()
    result = runner.invoke(app, ["import-promptfoo", str(config_path), "--cases-dir", str(cases)])
    assert result.exit_code == 0, result.output
    assert "3 imported" in result.output
    assert "Skipped assertion" in result.output  # the similar assertion

    capital = next(c for c in list_cases(cases) if c.name == "capital of France")
    save_trajectory(candidate("Paris, of course."), store / "cand1.jsonl")
    # No --judge: the case's own assertions are the check, llm-rubric
    # included — graded here by a mocked OpenAI provider.
    monkeypatch.setitem(
        __import__("sys").modules, "openai", fake_openai_module("PASS|0.9|accurate")
    )
    result = runner.invoke(
        app,
        [
            "eval-case",
            capital.case_id,
            "--candidate",
            "cand1",
            "--store-dir",
            str(store),
            "--cases-dir",
            str(cases),
        ],
        env={"OPENAI_API_KEY": "test-key"},
    )
    assert result.exit_code == 0, result.output


def test_cli_eval_case_rubric_without_key_fails_loudly(
    config_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cases = tmp_path / "cases"
    store = tmp_path / "runs"
    store.mkdir()
    runner = CliRunner()
    assert (
        runner.invoke(
            app, ["import-promptfoo", str(config_path), "--cases-dir", str(cases)]
        ).exit_code
        == 0
    )
    capital = next(c for c in list_cases(cases) if c.name == "capital of France")
    save_trajectory(candidate("Paris, of course."), store / "cand1.jsonl")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = runner.invoke(
        app,
        [
            "eval-case",
            capital.case_id,
            "--candidate",
            "cand1",
            "--store-dir",
            str(store),
            "--cases-dir",
            str(cases),
        ],
    )
    # Deterministic assertions pass, but the rubric cannot be graded
    # without a key, so the case fails instead of passing silently.
    assert result.exit_code == 1, result.output
    assert "llm-rubric" in result.output
    assert "OPENAI_API_KEY" in result.output


def test_rubric_only_test_imports_without_defaults(tmp_path: Path, cases_dir: Path):
    config = tmp_path / "promptfooconfig.yaml"
    config.write_text(
        "tests:\n"
        "  - description: rubric only\n"
        "    vars: {question: 'poem'}\n"
        "    assert: [{type: llm-rubric, value: 'poetic', threshold: 0.8}]\n",
        encoding="utf-8",
    )
    result = import_promptfoo_config(config, cases_dir=cases_dir)
    assert result.skipped_tests == []
    assert result.skipped_assertions == []
    assert len(result.imported) == 1
    case = result.imported[0]
    assert [(a.type, a.value, a.threshold) for a in case.assertions] == [
        ("llm-rubric", "poetic", 0.8)
    ]
    assert case.expected_final_answer is None


def test_all_unenforceable_test_skipped_without_defaults(tmp_path: Path, cases_dir: Path):
    config = tmp_path / "promptfooconfig.yaml"
    config.write_text(
        "tests:\n"
        "  - description: similar only\n"
        "    vars: {question: 'poem'}\n"
        "    assert: [{type: similar, value: 'a poem'}]\n"
        "  - description: empty rubric\n"
        "    vars: {question: 'poem'}\n"
        "    assert: [{type: llm-rubric}]\n",
        encoding="utf-8",
    )
    result = import_promptfoo_config(config, cases_dir=cases_dir)
    assert result.imported == []
    assert [s.test_name for s in result.skipped_tests] == ["similar only", "empty rubric"]
    assert {(s.test_name, s.type) for s in result.skipped_assertions} == {
        ("similar only", "similar"),
        ("empty rubric", "llm-rubric"),
    }
    assert list_cases(cases_dir) == []


def _rubric_case(tmp_path: Path, cases_dir: Path, threshold: float | None = None):
    config = tmp_path / "promptfooconfig.yaml"
    threshold_yaml = f", threshold: {threshold}" if threshold is not None else ""
    config.write_text(
        "tests:\n"
        "  - description: rubric only\n"
        "    vars: {question: 'poem'}\n"
        f"    assert: [{{type: llm-rubric, value: 'poetic'{threshold_yaml}}}]\n",
        encoding="utf-8",
    )
    return import_promptfoo_config(config, cases_dir=cases_dir).imported[0]


def test_rubric_assertion_pass_and_fail(tmp_path: Path, cases_dir: Path):
    case = _rubric_case(tmp_path, cases_dir)
    passing = check_case(case, candidate("roses are red"), rubric_judge=FakeRubricJudge(True))
    assert not passing.is_regression
    rubric_result = next(r for r in passing.judge_results if r.judge == "assertion:llm-rubric")
    assert rubric_result.passed and rubric_result.score == 0.9

    failing = check_case(
        case, candidate("roses are red"), rubric_judge=FakeRubricJudge(False, score=0.1)
    )
    assert failing.is_regression
    assert not next(r for r in failing.judge_results if r.judge == "assertion:llm-rubric").passed


def test_rubric_assertion_without_provider_fails_loudly(
    tmp_path: Path, cases_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    case = _rubric_case(tmp_path, cases_dir)
    diff = check_case(case, candidate("roses are red"))
    assert diff.is_regression
    rubric_result = next(r for r in diff.judge_results if r.judge == "assertion:llm-rubric")
    assert not rubric_result.passed
    assert "could not be evaluated" in rubric_result.reason
    assert "OPENAI_API_KEY" in rubric_result.reason
    # Direct assertion check fails closed the same way (no exception, no pass).
    direct = CaseAssertion(type="llm-rubric", value="poetic").check("roses are red")
    assert not direct.passed and "OPENAI_API_KEY" in direct.reason


def test_rubric_threshold_is_minimum_score(
    tmp_path: Path, cases_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    case = _rubric_case(tmp_path, cases_dir, threshold=0.8)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # Judge says PASS but scores below the imported threshold: fails.
    monkeypatch.setitem(
        __import__("sys").modules, "openai", fake_openai_module("PASS|0.6|somewhat poetic")
    )
    diff = check_case(case, candidate("roses are red"))
    assert diff.is_regression
    rubric_result = next(r for r in diff.judge_results if r.judge == "assertion:llm-rubric")
    assert not rubric_result.passed and "below threshold" in rubric_result.reason
    # Same threshold, score above it: passes.
    monkeypatch.setitem(
        __import__("sys").modules, "openai", fake_openai_module("PASS|0.9|very poetic")
    )
    assert not check_case(case, candidate("roses are red")).is_regression


def test_legacy_skipped_rubric_metadata_still_enforced(tmp_path: Path, cases_dir: Path):
    # A case imported before llm-rubric enforcement: the rubric lives in
    # promptfoo_skipped_assertions metadata, not in case.assertions.
    case = _rubric_case(tmp_path, cases_dir)
    legacy = case.model_copy(
        update={
            "assertions": [],
            "metadata": {
                **case.metadata,
                "promptfoo_skipped_assertions": [
                    {"type": "llm-rubric", "value": "poetic", "reason": "old import"},
                    {"type": "similar", "value": "a poem", "reason": "old import"},
                ],
            },
        }
    )
    assert not check_case(
        legacy, candidate("roses are red"), rubric_judge=FakeRubricJudge(True)
    ).is_regression
    assert check_case(
        legacy, candidate("roses are red"), rubric_judge=FakeRubricJudge(False)
    ).is_regression
