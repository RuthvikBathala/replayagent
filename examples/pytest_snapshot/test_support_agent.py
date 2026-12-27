"""Snapshot-test an agent with the agent_snapshot fixture.

Run from the repository root:

    pip install replayagent-eval pytest
    pytest examples/pytest_snapshot --replayagent-update   # record baselines once
    pytest examples/pytest_snapshot                        # check them on every change

Baselines land in __agent_snapshots__/ next to this file (set
``replayagent_snapshot_dir`` in your pytest config to keep them elsewhere).
This folder already has them committed, so the second command passes as-is. Change ``plan_tools`` in
support_agent.py, run pytest again, and the tool-call change fails the test.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent import support_agent  # noqa: E402


@pytest.mark.parametrize(
    "query",
    ["I forgot my password", "Where is my refund?", "How do I export my data?"],
)
def test_support_agent(agent_snapshot, query):
    agent_snapshot(support_agent, {"query": query}, model="router-v1")


def test_dropping_a_lookup_is_fine(agent_snapshot):
    # subset mode: the agent may skip tools, but may not call new ones.
    agent_snapshot(
        support_agent,
        {"query": "I forgot my password"},
        name="password_subset",
        judges=["tools"],
        tools_mode="subset",
    )
