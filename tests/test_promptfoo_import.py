"""Promptfoo import: suites become regression cases with assertions intact."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from replayagent import check_case, import_promptfoo_config, list_cases, load_case
from replayagent.cases import CaseAssertion
from replayagent.cli import app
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


def test_import_maps_vars_and_assertions(config_path: Path, cases_dir: Path):
    result = import_promptfoo_config(config_path, cases_dir=cases_dir)
    assert len(result.imported) == 3
    assert len(list_cases(cases_dir)) == 3

    capital = next(c for c in result.imported if c.name == "capital of France")
    assert capital.input == {"question": "What is the capital of France?"}
    assert capital.model == "openai:gpt-4o-mini"
    # defaultTest assertion merged in, contains kept as contains (not
    # flattened into an exact-match expectation).
    assert [a.type for a in capital.assertions] == ["not-contains", "contains"]
    assert capital.expected_final_answer is None
    assert capital.check_tool_calls is False

    arithmetic = next(c for c in result.imported if c.name == "arithmetic")
    assert arithmetic.expected_final_answer == "4"


def test_unenforceable_assertions_reported_not_dropped(config_path: Path, cases_dir: Path):
    result = import_promptfoo_config(config_path, cases_dir=cases_dir)
    skipped = {(s.test_name, s.type) for s in result.skipped_assertions}
    assert ("capital of France", "llm-rubric") in skipped
    assert ("rubric only", "llm-rubric") in skipped
    # The rubric-only test still enforces the defaultTest assertion, so
    # it imports; the mixed test records its skipped assertion in metadata.
    assert result.skipped_tests == []
    rubric = next(c for c in result.imported if c.name == "rubric only")
    assert [a.type for a in rubric.assertions] == ["not-contains"]
    capital = next(c for c in result.imported if c.name == "capital of France")
    assert capital.metadata["promptfoo_skipped_assertions"][0]["type"] == "llm-rubric"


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
    # Longer than "Paris" and the candidate called a tool: Promptfoo's
    # contains assertion allows both, so this is not a regression.
    diff = check_case(loaded, candidate("The capital of France is Paris."))
    assert not diff.is_regression
    # Wrong answer and the forbidden phrase both fail.
    assert check_case(loaded, candidate("The capital is London.")).is_regression
    assert check_case(loaded, candidate("As an AI, Paris.")).is_regression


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
        (CaseAssertion(type="llm-rubric", value="good"), "anything", False),
    ],
)
def test_case_assertion_semantics(assertion: CaseAssertion, answer: str, passed: bool):
    assert assertion.check(answer).passed is passed
    assert assertion.check(None).passed is False


def test_cli_import_and_eval_case(config_path: Path, tmp_path: Path):
    cases = tmp_path / "cases"
    store = tmp_path / "runs"
    store.mkdir()
    runner = CliRunner()
    result = runner.invoke(app, ["import-promptfoo", str(config_path), "--cases-dir", str(cases)])
    assert result.exit_code == 0, result.output
    assert "3 imported" in result.output
    assert "Skipped assertion" in result.output

    capital = next(c for c in list_cases(cases) if c.name == "capital of France")
    save_trajectory(candidate("Paris, of course."), store / "cand1.jsonl")
    # No --judge: the case's own assertions are the check.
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
    assert result.exit_code == 0, result.output


def test_all_unenforceable_test_skipped_without_defaults(tmp_path: Path, cases_dir: Path):
    config = tmp_path / "promptfooconfig.yaml"
    config.write_text(
        "tests:\n"
        "  - description: rubric only\n"
        "    vars: {question: 'poem'}\n"
        "    assert: [{type: llm-rubric, value: 'poetic'}]\n",
        encoding="utf-8",
    )
    result = import_promptfoo_config(config, cases_dir=cases_dir)
    assert result.imported == []
    assert [s.test_name for s in result.skipped_tests] == ["rubric only"]
    assert list_cases(cases_dir) == []
