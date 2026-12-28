"""Promptfoo import: suites become regression cases with assertions intact."""

import sys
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


def fake_openai_module(line: str, seen: list | None = None, models: list | None = None):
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
            if models is not None:
                models.append(kwargs.get("model"))
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    mod = types.ModuleType("openai")
    mod.OpenAI = lambda: _Client()
    return mod


def fake_anthropic_module(line: str, models: list | None = None):
    """Fake anthropic module whose messages.create returns `line`."""

    import types

    class _Block:
        text = line

    class _Resp:
        content = [_Block()]

    class _Messages:
        def create(self, **kwargs):
            if models is not None:
                models.append(kwargs.get("model"))
            return _Resp()

    class _Client:
        messages = _Messages()

    mod = types.ModuleType("anthropic")
    mod.Anthropic = lambda: _Client()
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


# --- Pinned grading provider (Promptfoo `provider:`) -----------------------


def _import_config(tmp_path: Path, name: str, text: str):
    """Import a one-test config from its own subdir; return (case, cases_dir)."""
    subdir = tmp_path / name
    subdir.mkdir(parents=True)
    config = subdir / "promptfooconfig.yaml"
    config.write_text(text, encoding="utf-8")
    cases = subdir / "cases"
    result = import_promptfoo_config(config, cases_dir=cases)
    assert len(result.imported) == 1, result.skipped_tests
    return result.imported[0], cases


def _rubric(case):
    return next(a for a in case.assertions if a.type == "llm-rubric")


def test_import_preserves_assertion_pinned_provider(tmp_path: Path):
    case, cases = _import_config(
        tmp_path,
        "assertion-pin",
        "tests:\n"
        "  - description: pinned\n"
        "    vars: {question: 'poem'}\n"
        "    assert:\n"
        "      - {type: contains, value: rose, provider: 'google:gemini-2.5-pro'}\n"
        "      - type: llm-rubric\n"
        "        value: poetic\n"
        "        provider: 'openai:gpt-4.1'\n",
    )
    rubric = _rubric(case)
    assert rubric.provider == "openai:gpt-4.1"
    assert rubric.provider_config_present is False
    # Deterministic assertions do not grade, so their provider is ignored.
    contains = next(a for a in case.assertions if a.type == "contains")
    assert contains.provider is None
    # The pin survives the round trip through the case file on disk.
    assert _rubric(load_case(case.case_id, cases)).provider == "openai:gpt-4.1"


@pytest.mark.parametrize(
    ("name", "config", "expected"),
    [
        (
            "default-only",
            "defaultTest:\n"
            "  options: {provider: 'openai:default-model'}\n"
            "tests:\n"
            "  - vars: {question: 'poem'}\n"
            "    assert: [{type: llm-rubric, value: poetic}]\n",
            "openai:default-model",
        ),
        (
            "test-over-default",
            "defaultTest:\n"
            "  options: {provider: 'openai:default-model'}\n"
            "tests:\n"
            "  - vars: {question: 'poem'}\n"
            "    options: {provider: 'anthropic:test-model'}\n"
            "    assert: [{type: llm-rubric, value: poetic}]\n",
            "anthropic:test-model",
        ),
        (
            "assertion-over-test-and-default",
            "defaultTest:\n"
            "  options: {provider: 'openai:default-model'}\n"
            "tests:\n"
            "  - vars: {question: 'poem'}\n"
            "    options: {provider: 'anthropic:test-model'}\n"
            "    assert:\n"
            "      - {type: llm-rubric, value: poetic, provider: 'openai:assertion-model'}\n",
            "openai:assertion-model",
        ),
        (
            # A defaultTest rubric merged into a test is graded by the
            # test's pinned provider when it has none of its own.
            "default-assert-test-pin",
            "defaultTest:\n"
            "  options: {provider: 'openai:default-model'}\n"
            "  assert: [{type: llm-rubric, value: poetic}]\n"
            "tests:\n"
            "  - vars: {question: 'poem'}\n"
            "    options: {provider: 'anthropic:test-model'}\n"
            "    assert: [{type: contains, value: rose}]\n",
            "anthropic:test-model",
        ),
    ],
)
def test_import_provider_fallback_precedence(tmp_path: Path, name, config, expected):
    case, _ = _import_config(tmp_path, name, config)
    assert _rubric(case).provider == expected


def test_dict_provider_imports_id_only_and_never_persists_config(tmp_path: Path):
    secret = "sk-test-secret-do-not-store"
    template = (
        "tests:\n"
        "  - vars: {question: 'poem'}\n"
        "    assert:\n"
        "      - type: llm-rubric\n"
        "        value: poetic\n"
        "        provider:\n"
        "          id: 'anthropic:messages:claude-sonnet-4-6'\n"
        "          config: {apiKey: SECRET, apiBaseUrl: 'https://example.invalid'}\n"
    )
    case, cases = _import_config(tmp_path, "dict-pin", template.replace("SECRET", secret))
    rubric = _rubric(case)
    assert rubric.provider == "anthropic:messages:claude-sonnet-4-6"
    assert rubric.provider_config_present is True
    on_disk = "".join(p.read_text(encoding="utf-8") for p in cases.glob("*.json"))
    for leaked in (secret, "apiKey", "apiBaseUrl", "example.invalid"):
        assert leaked not in on_disk
        assert leaked not in case.model_dump_json()
    # Rotating the secret does not mint a new case (config is not hashed).
    config = tmp_path / "dict-pin" / "promptfooconfig.yaml"
    config.write_text(template.replace("SECRET", "sk-rotated-secret"), encoding="utf-8")
    again = import_promptfoo_config(config, cases_dir=cases)
    assert again.imported == [] and len(again.existing) == 1
    assert "sk-rotated-secret" not in "".join(
        p.read_text(encoding="utf-8") for p in cases.glob("*.json")
    )

    # An empty config mapping is not config: id imports clean.
    clean, _ = _import_config(
        tmp_path,
        "dict-pin-empty-config",
        "tests:\n"
        "  - vars: {question: 'poem'}\n"
        "    assert:\n"
        "      - type: llm-rubric\n"
        "        value: poetic\n"
        "        provider: {id: 'openai:gpt-4.1', config: {}}\n",
    )
    assert _rubric(clean).provider == "openai:gpt-4.1"
    assert _rubric(clean).provider_config_present is False


def test_pinned_provider_grades_rubric_over_env_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    case, _ = _import_config(
        tmp_path,
        "pinned-grades",
        "tests:\n"
        "  - vars: {question: 'poem'}\n"
        "    assert:\n"
        "      - type: llm-rubric\n"
        "        value: poetic\n"
        "        provider: 'anthropic:messages:claude-sonnet-4-6'\n",
    )
    # Both keys set: the env default would pick OpenAI (which would
    # FAIL here); the pin must win and grade with the pinned model.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    openai_models: list = []
    anthropic_models: list = []
    monkeypatch.setitem(
        sys.modules, "openai", fake_openai_module("FAIL|0.1|no", models=openai_models)
    )
    monkeypatch.setitem(
        sys.modules, "anthropic", fake_anthropic_module("PASS|0.9|poetic", anthropic_models)
    )
    diff = check_case(case, candidate("roses are red"))
    assert not diff.is_regression
    assert anthropic_models == ["claude-sonnet-4-6"]
    assert openai_models == []
    result = next(r for r in diff.judge_results if r.judge == "assertion:llm-rubric")
    assert result.details["provider"] == "anthropic"
    assert result.details["model"] == "claude-sonnet-4-6"
    assert result.details["pinned_provider"] == "anthropic:messages:claude-sonnet-4-6"


@pytest.mark.parametrize(
    ("provider", "vendor", "model"),
    [
        ("openai:gpt-4.1", "openai", "gpt-4.1"),
        ("openai:chat:gpt-4.1", "openai", "gpt-4.1"),
        ("openai:responses:gpt-5", "openai", "gpt-5"),
        ("anthropic:claude-sonnet-4-6", "anthropic", "claude-sonnet-4-6"),
        ("anthropic:messages:claude-sonnet-4-6", "anthropic", "claude-sonnet-4-6"),
    ],
)
def test_pinned_provider_id_forms(provider, vendor, model, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    models: list = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai_module("PASS|0.9|ok", models=models))
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic_module("PASS|0.9|ok", models))
    assertion = CaseAssertion(type="llm-rubric", value="poetic", provider=provider)
    result = assertion.check("roses are red")
    assert result.passed, result.reason
    assert models == [model]
    assert result.details["provider"] == vendor


def test_explicit_rubric_judge_overrides_pin():
    # Even an unsupported pin is bypassed by an explicit judge — the
    # --llm-provider/--llm-model (--grader) escape hatch.
    assertion = CaseAssertion(type="llm-rubric", value="poetic", provider="google:gemini-2.5-pro")
    result = assertion.check("roses are red", rubric_judge=FakeRubricJudge(True))
    assert result.passed


@pytest.mark.parametrize(
    "provider",
    [
        "google:gemini-2.5-pro",
        "typesafe:some-model",
        "openai:decisions:gpt-4.1",
        "openai:embedding:text-embedding-3-small",
        "gpt-4.1",  # bare model, no vendor
        "openai",  # bare vendor, no model
        "openai:chat",  # form with no model
    ],
)
def test_unsupported_pinned_provider_fails_loudly(provider, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    models: list = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai_module("PASS|0.9|ok", models=models))
    monkeypatch.setitem(sys.modules, "anthropic", fake_anthropic_module("PASS|0.9|ok", models))
    assertion = CaseAssertion(type="llm-rubric", value="poetic", provider=provider)
    result = assertion.check("roses are red")
    assert not result.passed
    assert provider in result.reason
    assert "--llm-provider" in result.reason
    # Never silently graded by a different model.
    assert models == []


def test_config_flagged_provider_fails_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    case, _ = _import_config(
        tmp_path,
        "config-flagged",
        "tests:\n"
        "  - vars: {question: 'poem'}\n"
        "    assert:\n"
        "      - type: llm-rubric\n"
        "        value: poetic\n"
        "        provider:\n"
        "          id: 'openai:gpt-4.1'\n"
        "          config: {apiKey: 'sk-not-stored'}\n",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    models: list = []
    monkeypatch.setitem(sys.modules, "openai", fake_openai_module("PASS|0.9|ok", models=models))
    diff = check_case(case, candidate("roses are red"))
    assert diff.is_regression
    result = next(r for r in diff.judge_results if r.judge == "assertion:llm-rubric")
    assert not result.passed
    assert "openai:gpt-4.1" in result.reason
    assert "config" in result.reason
    assert "--llm-provider" in result.reason
    assert models == []  # not graded without the config
    # An explicit judge still overrides the config-flagged pin.
    assert not check_case(
        case, candidate("roses are red"), rubric_judge=FakeRubricJudge(True)
    ).is_regression


def test_pinned_provider_missing_key_fails_naming_that_key(
    monkeypatch: pytest.MonkeyPatch,
):
    # OpenAI key present, but the pin is Anthropic: fail naming the
    # Anthropic key instead of grading with OpenAI.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assertion = CaseAssertion(
        type="llm-rubric", value="poetic", provider="anthropic:claude-sonnet-4-6"
    )
    result = assertion.check("roses are red")
    assert not result.passed
    assert "ANTHROPIC_API_KEY" in result.reason


def test_old_case_json_without_provider_fields_loads():
    assertion = CaseAssertion.model_validate({"type": "llm-rubric", "value": "poetic"})
    assert assertion.provider is None
    assert assertion.provider_config_present is False


def test_reimport_with_changed_options_pin_not_shadowed(tmp_path: Path):
    template = (
        "tests:\n"
        "  - vars: {question: 'poem'}\n"
        "    options: {provider: 'PIN'}\n"
        "    assert: [{type: llm-rubric, value: poetic}]\n"
    )
    case, cases = _import_config(tmp_path, "pin-change", template.replace("PIN", "openai:a"))
    config = tmp_path / "pin-change" / "promptfooconfig.yaml"
    # Same pin: idempotent. Changed pin: a new case, not "already
    # present" with the stale grader.
    same = import_promptfoo_config(config, cases_dir=cases)
    assert same.imported == [] and len(same.existing) == 1
    config.write_text(template.replace("PIN", "openai:b"), encoding="utf-8")
    changed = import_promptfoo_config(config, cases_dir=cases)
    assert len(changed.imported) == 1
    assert changed.imported[0].case_id != case.case_id
    assert _rubric(changed.imported[0]).provider == "openai:b"


def test_cli_eval_case_honours_pin_and_flag_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    case, cases = _import_config(
        tmp_path,
        "cli-pin",
        "tests:\n"
        "  - vars: {question: 'poem'}\n"
        "    assert:\n"
        "      - type: llm-rubric\n"
        "        value: poetic\n"
        "        provider: 'anthropic:claude-sonnet-4-6'\n",
    )
    store = tmp_path / "runs"
    store.mkdir()
    save_trajectory(candidate("roses are red"), store / "cand1.jsonl")
    anthropic_models: list = []
    openai_models: list = []
    monkeypatch.setitem(
        sys.modules, "anthropic", fake_anthropic_module("PASS|0.9|poetic", anthropic_models)
    )
    monkeypatch.setitem(
        sys.modules, "openai", fake_openai_module("FAIL|0.1|no", models=openai_models)
    )
    runner = CliRunner()
    env = {"OPENAI_API_KEY": "test-key", "ANTHROPIC_API_KEY": "test-key"}
    base = [
        "eval-case",
        case.case_id,
        "--candidate",
        "cand1",
        "--store-dir",
        str(store),
        "--cases-dir",
        str(cases),
    ]
    # No flags: the pinned Anthropic grader runs (env alone would
    # have picked OpenAI and failed the case).
    result = runner.invoke(app, base, env=env)
    assert result.exit_code == 0, result.output
    assert anthropic_models == ["claude-sonnet-4-6"]
    assert openai_models == []
    # --llm-provider overrides the pin, like Promptfoo's --grader.
    result = runner.invoke(app, [*base, "--llm-provider", "openai"], env=env)
    assert result.exit_code == 1, result.output
    assert len(openai_models) == 1
