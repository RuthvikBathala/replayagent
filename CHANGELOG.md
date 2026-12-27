# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-27

First public release on PyPI, as `replayagent-eval`. Install it with
`pip install replayagent-eval`; the import name and the CLI command stay
`replayagent`.

replayagent records real AI agent runs (LLM calls, tool calls, results and the
final answer), replays them against a new model or config, and diffs the two
trajectories with pluggable judges. `replayagent eval` exits non-zero on a
regression, so it drops straight into CI.

### Added

- pytest plugin with an `agent_snapshot` fixture: record a baseline trajectory
  with `pytest --replayagent-update`, then fail the test when a later run
  regresses. Registered automatically through the `pytest11` entry point.
- `replayagent.testing`: `assert_no_regression` and `assert_matches_case`
  helpers that raise a readable `AgentRegression` (an `AssertionError`).
- Runnable, keyless examples: a pytest snapshot suite and a Promptfoo import,
  plus a guide for teams moving off OpenAI's hosted Evals.
- Two more keyless examples: a tool-calling OpenAI SDK agent (`--live` uses the
  real API) and a LangGraph agent loop, each caught dropping its tool call.
- A 20-second terminal demo in the README, rendered from `docs/demo.tape` with
  VHS.
- Record, replay and diff agent trajectories from Python (`record`, `replay`,
  `diff_trajectories`) or the `replayagent` CLI. Runs are stored as JSONL
  under `.replayagent/runs/`.
- Judges: `exact`, `contains`, `similarity` (offline, no API keys), `tools`
  (strict, unordered, subset and superset modes, with optional argument
  checks), `llm` (LLM-as-judge on final answers) and `llm-trajectory`
  (LLM-as-judge over every tool call, argument and result).
- Regression cases: promote a failed run into a reusable case with a corrected
  expectation, then check future runs against it with `eval-case`.
- Production traces: `ingest` traces, cluster the failures, auto-draft a case
  per cluster, and promote reviewed drafts.
- Promptfoo import: turn a `promptfooconfig.yaml` suite into regression cases,
  including `llm-rubric` assertions enforced through the LLM judge.
- Reports in the terminal or as HTML (`replayagent report --format html`).
- Adapters for LangGraph (`replayagent-eval[langgraph]`) and the OpenAI SDK
  (`replayagent-eval[openai]`).
- An experimental, local-only hosted service (`replayagent-hosted`), stdlib
  only. Not deployed anywhere.

Tested on Python 3.10, 3.11 and 3.12. Core dependencies: pydantic, typer, rich
and pyyaml.

[0.1.0]: https://github.com/RuthvikBathala/replayagent/releases/tag/v0.1.0
