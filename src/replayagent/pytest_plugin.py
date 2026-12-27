"""pytest plugin: snapshot-test AI agent trajectories.

Installed automatically with replayagent (registered through the ``pytest11``
entry point). It adds the ``agent_snapshot`` fixture::

    def test_support_agent(agent_snapshot):
        agent_snapshot(my_agent, {"query": "reset my password"})

The first run fails and asks you to record a baseline with
``pytest --replayagent-update``; that writes the trajectory to an
``__agent_snapshots__/`` folder next to the test file. Commit it. Every later run executes the
agent again and fails if the new trajectory regresses against the saved
one (a judge fails, or the tool-call sequence changes).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from replayagent.recorder import Recorder, load_run, save_trajectory
from replayagent.replay import AgentFn
from replayagent.testing import (
    DEFAULT_JUDGES,
    AgentRegression,
    JudgeSpec,
    assert_matches_case,
    assert_no_regression,
)
from replayagent.trajectory import Trajectory

__all__ = ["AgentRegression", "AgentSnapshot", "assert_matches_case", "assert_no_regression"]

SNAPSHOT_FOLDER = "__agent_snapshots__"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("replayagent", "agent trajectory snapshots (replayagent)")
    group.addoption(
        "--replayagent-update",
        action="store_true",
        default=False,
        help="Record or overwrite agent_snapshot baselines instead of checking them.",
    )
    parser.addini(
        "replayagent_snapshot_dir",
        help=(
            "Directory for agent_snapshot baselines, relative to the rootdir "
            f"(default: a {SNAPSHOT_FOLDER}/ folder next to each test file)."
        ),
        default="",
    )


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "snapshot"


class AgentSnapshot:
    """Callable returned by the ``agent_snapshot`` fixture."""

    def __init__(self, snapshot_dir: Path, default_name: str, update: bool) -> None:
        self.snapshot_dir = snapshot_dir
        self.default_name = default_name
        self.update = update
        self._used: set[str] = set()

    def path_for(self, name: str) -> Path:
        return self.snapshot_dir / f"{name}.jsonl"

    def __call__(
        self,
        agent_fn: AgentFn | Callable[[dict[str, Any], Recorder], Any],
        input: dict[str, Any],
        *,
        name: str | None = None,
        agent_name: str | None = None,
        model: str = "unknown",
        judges: Sequence[JudgeSpec] = DEFAULT_JUDGES,
        tools_mode: str = "strict",
        check_arguments: bool = False,
    ) -> Trajectory:
        """Run ``agent_fn`` on ``input`` and check it against the saved baseline.

        ``name`` defaults to the test's name; give each call its own name when
        one test checks several inputs. Returns the new trajectory.
        """
        snap_name = _safe_name(name or self.default_name)
        if snap_name in self._used:
            raise ValueError(
                f"agent_snapshot name {snap_name!r} is already used in this test; "
                "pass name=... to tell the snapshots apart"
            )
        self._used.add(snap_name)

        rec = Recorder(
            agent_name or snap_name,
            model=model,
            input=dict(input),
            run_id=snap_name,
            autosave=False,
        )
        agent_fn(dict(input), rec)
        candidate = rec.trajectory
        path = self.path_for(snap_name)

        if self.update:
            save_trajectory(candidate, path)
            return candidate
        if not path.exists():
            pytest.fail(
                f"No agent snapshot {snap_name!r} at {path}. "
                "Run pytest --replayagent-update to record it, then commit the file.",
                pytrace=False,
            )
        baseline = load_run(snap_name, store_dir=path.parent)
        failure: str | None = None
        try:
            assert_no_regression(
                baseline,
                candidate,
                judges=judges,
                tools_mode=tools_mode,
                check_arguments=check_arguments,
            )
        except AgentRegression as exc:
            failure = str(exc)
        if failure is not None:
            pytest.fail(
                f"{failure}\n  baseline: {path}\n"
                "  If the new behaviour is correct, re-record with pytest --replayagent-update.",
                pytrace=False,
            )
        return candidate


@pytest.fixture()
def agent_snapshot(request: pytest.FixtureRequest) -> AgentSnapshot:
    """Snapshot-test an agent run against a committed baseline trajectory."""
    config = request.config
    configured = str(config.getini("replayagent_snapshot_dir") or "").strip()
    if configured:
        snapshot_dir = Path(configured)
        if not snapshot_dir.is_absolute():
            snapshot_dir = Path(config.rootpath) / snapshot_dir
    else:
        snapshot_dir = Path(request.path).parent / SNAPSHOT_FOLDER
    # The test's node id after the file path keeps names unique within a file
    # (TestA::test_x and TestB::test_x differ); with one shared snapshot
    # directory, the file name is added so tests in different files differ too.
    file_part, *test_parts = request.node.nodeid.split("::")
    default_name = "__".join(test_parts) or request.node.name
    if configured:
        default_name = f"{Path(file_part).stem}__{default_name}"
    return AgentSnapshot(
        snapshot_dir=snapshot_dir,
        default_name=default_name,
        update=bool(config.getoption("--replayagent-update")),
    )
