"""Tests for the agent_snapshot pytest fixture and the testing helpers."""

import pytest

from replayagent.testing import AgentRegression, assert_no_regression, build_judges
from tests.conftest import make_trajectory

pytest_plugins = ["pytester"]

AGENT_MODULE = """
def agent(input_data, rec):
    rec.llm_call(messages=[{"role": "user", "content": input_data["query"]}], response="ok")
    for tool in TOOLS:
        rec.tool_call(name=tool, arguments={"q": input_data["query"]})
        rec.tool_result(name=tool, result={"ok": True})
    rec.final_answer(ANSWER)


def test_agent(agent_snapshot):
    agent_snapshot(agent, {"query": "reset my password"})
"""


def _write(pytester, tools=("reset_password",), answer="Done."):
    pytester.makepyfile(test_agent=f"TOOLS = {list(tools)!r}\nANSWER = {answer!r}\n" + AGENT_MODULE)


def test_missing_snapshot_fails_with_hint(pytester):
    _write(pytester)
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*No agent snapshot 'test_agent-*'*--replayagent-update*"])


def test_update_records_then_check_passes(pytester):
    _write(pytester)
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=1)
    snapshots = list((pytester.path / "__agent_snapshots__").glob("test_agent-*.jsonl"))
    assert len(snapshots) == 1
    pytester.runpytest().assert_outcomes(passed=1)


def test_changed_tool_calls_fail(pytester):
    _write(pytester)
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=1)
    _write(pytester, tools=("lookup_user", "reset_password"))
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*agent regression*", "*FAIL tool_calls*"])


def test_changed_answer_fails_and_update_accepts_it(pytester):
    _write(pytester)
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=1)
    _write(pytester, answer="Password reset.")
    pytester.runpytest().assert_outcomes(failed=1)
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=1)
    pytester.runpytest().assert_outcomes(passed=1)


def test_snapshot_dir_ini_option(pytester):
    pytester.makeini("[pytest]\nreplayagent_snapshot_dir = snaps\n")
    _write(pytester)
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=1)
    assert len(list((pytester.path / "snaps").glob("test_agent__test_agent-*.jsonl"))) == 1


def test_same_method_name_in_two_classes_gets_two_snapshots(pytester):
    pytester.makepyfile(
        test_classes="""
def agent(input_data, rec):
    rec.final_answer(str(input_data["q"]))

class TestA:
    def test_x(self, agent_snapshot):
        agent_snapshot(agent, {"q": "a"})

class TestB:
    def test_x(self, agent_snapshot):
        agent_snapshot(agent, {"q": "b"})
"""
    )
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=2)
    snaps = sorted(p.name for p in (pytester.path / "__agent_snapshots__").iterdir())
    assert len(snaps) == 2
    assert snaps[0].startswith("TestA__test_x-") and snaps[1].startswith("TestB__test_x-")
    pytester.runpytest().assert_outcomes(passed=2)


_SAME_NAME = """
def agent(input_data, rec):
    rec.final_answer(ANSWER)

def test_x(agent_snapshot):
    agent_snapshot(agent, {"q": 1})
"""


def test_same_test_name_in_sibling_files_gets_two_snapshots(pytester):
    pytester.makepyfile(
        test_a="ANSWER = 'a'\n" + _SAME_NAME,
        test_b="ANSWER = 'b'\n" + _SAME_NAME,
    )
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=2)
    assert len(list((pytester.path / "__agent_snapshots__").iterdir())) == 2
    pytester.runpytest().assert_outcomes(passed=2)


def test_same_file_name_in_two_folders_with_shared_dir(pytester):
    pytester.makeini("[pytest]\nreplayagent_snapshot_dir = snaps\n")
    for folder, answer in (("one", "a"), ("two", "b")):
        sub = pytester.mkpydir(folder)
        (sub / "test_same.py").write_text(f"ANSWER = {answer!r}\n" + _SAME_NAME)
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=2)
    assert len(list((pytester.path / "snaps").iterdir())) == 2
    pytester.runpytest().assert_outcomes(passed=2)


def test_double_underscores_in_names_do_not_collide(pytester):
    pytester.makepyfile(
        test_dunder="""
def agent(input_data, rec):
    rec.final_answer(str(input_data["q"]))

class TestA:
    def test__B__test_x(self, agent_snapshot):
        agent_snapshot(agent, {"q": 1})

class TestA__test__B:
    def test_x(self, agent_snapshot):
        agent_snapshot(agent, {"q": 2})
"""
    )
    pytester.runpytest("--replayagent-update").assert_outcomes(passed=2)
    assert len(list((pytester.path / "__agent_snapshots__").iterdir())) == 2
    pytester.runpytest().assert_outcomes(passed=2)


def test_duplicate_snapshot_name_in_one_test_errors(pytester):
    pytester.makepyfile(
        test_dup="""
def agent(input_data, rec):
    rec.final_answer("ok")

def test_twice(agent_snapshot):
    agent_snapshot(agent, {"q": 1})
    agent_snapshot(agent, {"q": 2})
"""
    )
    result = pytester.runpytest("--replayagent-update")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*already used in this test*"])


def test_assert_no_regression_passes_for_identical_runs():
    base = make_trajectory()
    diff = assert_no_regression(base, make_trajectory(run_id="cand"))
    assert not diff.is_regression


def test_assert_no_regression_raises_with_readable_message():
    base = make_trajectory()
    cand = make_trajectory(run_id="cand", tools=("other_tool",))
    with pytest.raises(AgentRegression) as excinfo:
        assert_no_regression(base, cand)
    assert "FAIL tool_calls" in str(excinfo.value)
    assert excinfo.value.diff.is_regression


def test_subset_mode_accepts_dropped_call():
    base = make_trajectory(tools=("lookup_user", "reset_password"))
    cand = make_trajectory(run_id="cand", tools=("reset_password",))
    assert_no_regression(base, cand, tools_mode="subset")


def test_build_judges_rejects_bad_tools_mode():
    with pytest.raises(ValueError):
        build_judges(["tools"], tools_mode="sideways")
