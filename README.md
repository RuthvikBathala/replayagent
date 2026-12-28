# replayagent

[![CI](https://github.com/RuthvikBathala/replayagent/actions/workflows/ci.yml/badge.svg)](https://github.com/RuthvikBathala/replayagent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/RuthvikBathala/replayagent/blob/main/LICENSE)

**Record, replay, and regression-test AI agent trajectories. pytest for AI agents.**

![replayagent recording a run, replaying it on a cheaper model, and failing on the changed answer](https://raw.githubusercontent.com/RuthvikBathala/replayagent/main/docs/demo.gif)

Model upgrades break agents silently. A new model version answers slightly differently,
calls tools in a different order, or drops a tool call entirely — and nothing in your
CI catches it, because there was nothing to catch it *against*. replayagent fixes that:
record real agent runs, replay them against new models or configs, and diff the
trajectories with pluggable judges. If anything regresses, your pipeline fails.

## How it works

1. **Record** — capture an agent run (LLM calls, tool calls, results, final answer) as a
   typed trajectory, stored as JSONL under `.replayagent/runs/`.
2. **Replay** — re-execute your agent function against the recorded input with a new
   model or config, capturing a fresh trajectory.
3. **Eval** — diff the two trajectories step-by-step, run judges (exact match, tool-call
   sequence, semantic similarity, LLM-as-judge), and get a verdict. Exits non-zero on
   regression, so it drops straight into CI.

## Quickstart

```bash
pip install replayagent-eval
```

```python
from replayagent import record, replay, diff_trajectories
from replayagent.judges import ExactMatchJudge, ToolCallJudge

# 1. Record a baseline run
with record("support-agent", model="gpt-4o", input={"query": "reset my password"}) as rec:
    rec.llm_call(messages=[{"role": "user", "content": "reset my password"}],
                 response="I'll reset it now.", model="gpt-4o")
    rec.tool_call(name="reset_password", arguments={"user": "amy"})
    rec.tool_result(name="reset_password", result={"ok": True})
    rec.final_answer("Done — your password has been reset.")
baseline = rec.trajectory

# 2. Replay with a new model
def my_agent_v2(input_data, recorder):
    recorder.llm_call(messages=[{"role": "user", "content": input_data["query"]}],
                     response="On it.", model="gpt-4o-mini")
    recorder.tool_call(name="reset_password", arguments={"user": "amy"})
    recorder.tool_result(name="reset_password", result={"ok": True})
    recorder.final_answer("Done — your password has been reset.")

candidate = replay(baseline, my_agent_v2, model="gpt-4o-mini")

# 3. Diff + judge
diff = diff_trajectories(baseline, candidate, judges=[ExactMatchJudge(), ToolCallJudge()])
print("regression:", diff.is_regression)  # False — same tools, same answer
```

### pytest plugin: snapshot-test your agent

Installing replayagent also installs a pytest plugin with an `agent_snapshot`
fixture. It runs your agent, saves the trajectory as a baseline next to the
test, and fails the test when a later run regresses against it.

```python
def test_password_reset(agent_snapshot):
    agent_snapshot(my_agent, {"query": "I forgot my password"}, model="gpt-4o-mini")
```

```bash
pytest --replayagent-update   # record baselines into __agent_snapshots__/, then commit them
pytest                        # fails if the tool calls or the final answer change
```

Options: `judges=[...]` (default `["exact", "tools"]`), `tools_mode=`
(`strict`, `unordered`, `subset`, `superset`), `check_arguments=True`, and
`name=` to keep several snapshots in one test. Set `replayagent_snapshot_dir`
in your pytest config to store baselines in one folder instead. Outside pytest,
`replayagent.testing.assert_no_regression` and `assert_matches_case` raise an
`AssertionError` with the same readable message. See
[`examples/pytest_snapshot/`](https://github.com/RuthvikBathala/replayagent/tree/main/examples/pytest_snapshot)
for a runnable example that needs no API key.

### CLI

```bash
replayagent init                                  # set up .replayagent/ in your project
replayagent record --query "summarize this doc"   # record a demo run (no API keys)
replayagent list                                  # list recorded runs
replayagent replay <run-id> --model gpt-4o-mini   # replay + diff + judge
replayagent eval <run-id> --candidate <new-id>     # judge only; exits 1 on regression
replayagent report <run-id> --candidate <new-id> --format html -o report.html
replayagent promote <run-id> --reason "broke in prod"  # save a run as a regression case
replayagent cases                                   # list regression cases
replayagent eval-case <case-id> --candidate <new-id>   # check a run against a case
replayagent ingest traces.json                      # ingest production traces into the run store
replayagent clusters traces.json                    # cluster the failures in an upload
replayagent draft-cases traces.json                 # auto-draft a case per failure cluster
replayagent drafts                                  # list drafts awaiting review
replayagent promote-draft <draft-id>                # promote a reviewed draft into a case
replayagent import-promptfoo promptfooconfig.yaml   # import a Promptfoo suite as cases
```

### Regression cases: turn production failures into tests

Agents pass their evals and still fail real users — and that failure is usually
lost. A regression case preserves it: promote the failed run, correct what it
*should* have done, and every future version is checked against it, so a fixed
failure stays fixed.

```bash
# The run's own answer was wrong, so record the correct expectation:
replayagent promote <run-id> --reason "told a customer the refund was approved" \
    --expected-answer "Your refund is still pending."
replayagent eval-case <case-id> --candidate <new-run-id>   # exits 1 until it's fixed
```

```python
from replayagent import promote_run, check_case

case = promote_run("abc123", reason="wrong tool in prod",
                   expected_final_answer="Refund is still pending.",
                   expected_tool_calls=["check_refund_status"])
diff = check_case(case, candidate_trajectory)  # TrajectoryDiff, .is_regression
```

Cases are plain JSON under `.replayagent/cases/`. Expectations default to the
run itself; `--expected-answer` / `expected_tool_calls` override them when a
reviewer knows the right behaviour. The original run is kept untouched inside
the case for provenance.

### Importing a Promptfoo suite

Moving off OpenAI's hosted Evals? The step-by-step guide is in
[docs/migrating-from-openai-evals.md](https://github.com/RuthvikBathala/replayagent/blob/main/docs/migrating-from-openai-evals.md),
with a runnable example in [`examples/promptfoo/`](https://github.com/RuthvikBathala/replayagent/tree/main/examples/promptfoo).

OpenAI shut down its hosted Evals product on 2026-11-30 and points migrants at
Promptfoo, so plenty of suites now live in `promptfooconfig.yaml`. Import one
and each test becomes a regression case — `vars` become the case input and the
assertions become case assertions that `eval-case` enforces with their original
meaning: deterministic ones (`equals`, `contains`, `icontains`, `regex`,
`contains-all`, `is-json`, ...) are checked directly (a `contains` check stays
a contains check; it is not flattened into exact match), and `llm-rubric`
assertions are graded by the LLM judge against the rubric text — the candidate
answer must satisfy the rubric, and reach the assertion's `threshold` score
when one is set. A rubric-only test imports as a case whose check is that
rubric. `defaultTest` vars/assertions merge into every test, and
`tests: file://tests.yaml` external files resolve relative to the config.

Grading a rubric needs an LLM API key at `eval-case` time: set
`OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` (picked automatically when it is the
only key set; force a provider/model with `--llm-provider` / `--llm-model`).
With no key available the rubric assertion fails with that reason instead of
passing silently. A pinned grading provider is imported and enforced: a
rubric's `provider` (else the test's `options.provider`, else
`defaultTest.options.provider` — assertion wins, as in Promptfoo) decides
who grades it, so `provider: openai:gpt-4.1` is graded by that model, not by
whatever the environment picks. `--llm-provider` / `--llm-model` overrides
the pin (Promptfoo's `--grader`). Only the provider id is stored: a
mapping-form provider's `config` (which can hold an `apiKey`) is never
written to the case file, and a rubric pinned to a grader replayagent cannot
run — a non-OpenAI/Anthropic provider, or one carrying config — fails loudly
naming the grader instead of silently grading with a different model. Cases
imported before rubric enforcement (rubric recorded in
`promptfoo_skipped_assertions` metadata) are enforced too, no re-import
needed — though their threshold was not recorded, so the judge's pass/fail
decides there.

Assertions replayagent still cannot enforce (`similar`, `javascript`,
`python`, ...) are reported at import and recorded in the case metadata —
never silently dropped. A test with no enforceable assertion at all is
skipped and reported rather than becoming a case that passes any candidate.
Import is idempotent: re-importing the same config reports cases as already
present instead of duplicating them (`--overwrite` refreshes them). CSV/XLSX
test files and Python test generators are rejected; the importer never
executes code from an imported config.

```bash
replayagent import-promptfoo promptfooconfig.yaml
replayagent cases                                  # imported cases listed here
OPENAI_API_KEY=... replayagent eval-case <case-id> --candidate <run-id>
# assertions are the check, llm-rubric included; --llm-provider anthropic
# --llm-model <model> selects who grades the rubric
```

```python
from replayagent import import_promptfoo_config
result = import_promptfoo_config("promptfooconfig.yaml")
print(len(result.imported), result.skipped_tests, result.skipped_assertions)
```

### From production traces to cases (ingest → cluster → draft → promote)

You don't have to record failures locally — upload the traces you already
have. `replayagent ingest` accepts a JSON file (a list, or `{"traces": [...]}`)
of Langfuse/OTel-shaped traces: each trace has an `id`, optional
`name`/`model`, an `input`, ordered `steps` (`llm_call` / `tool_call` /
`tool_result` / `final_answer`), a final `status` or `error`, and an optional
`expected` behaviour. See `examples/production_traces.json` for a sample and
the `replayagent.ingest` module docstring for the full accepted schema.

Failures are detected deterministically (explicit error status, a step error,
or a final answer that doesn't match the recorded `expected` behaviour) and
clustered by failing tool + normalised error signature, so one root cause
appears once with a count (`replayagent clusters`). `replayagent draft-cases`
then writes one **draft** case per cluster under `.replayagent/drafts/`,
pre-filled from a representative failed trace and marked `draft: true` in its
metadata. Drafts are *not* cases yet: a human reviews one — above all the
expected answer, since a failed run's own answer is usually wrong — and
`replayagent promote-draft <draft-id> [--expected-answer "..."]` sends it
through the normal promote flow into `.replayagent/cases/`, where `eval-case`
checks future runs against it like any other case. No LLM calls are made;
the judging seam (`FailureJudge`) defaults to a deterministic exact-match
check against the recorded expectation.

`replayagent eval` exits non-zero when any judge fails or the tool-call sequence
changed — wire it into CI:

```yaml
# .github/workflows/agent-eval.yml
- run: pip install replayagent-eval
- run: replayagent eval $BASELINE_RUN --candidate $CANDIDATE_RUN --judge exact --judge tools
```

### Judges

| Judge | What it checks |
|---|---|
| `exact` | Final answers are exactly equal |
| `contains` | Final answer contains a string or regex |
| `similarity` | Offline token-overlap similarity ≥ threshold (no API needed) |
| `tools` | Tool calls match in `strict` (default, in order), `unordered`, `subset` (no extras), or `superset` (at least the baseline) mode; optionally checks call arguments too |
| `llm` | LLM-as-judge via OpenAI/Anthropic on the final answers only (only runs with API keys set) |
| `llm-trajectory` | LLM-as-judge over the whole trajectory — every tool call with its arguments and results — so a candidate that reaches the right answer by the wrong path (missing, extra, or wrong-argument calls) still fails |

```python
from replayagent.judges import get_judge
judge = get_judge("similarity", threshold=0.8)
# Trajectory-match modes follow LangChain agentevals; check_arguments
# catches the right tool called with the wrong arguments:
judge = get_judge("tools", mode="superset", check_arguments=True)
```

The same two knobs are flags on `eval`, `replay`, `eval-case`, and `report`:

```bash
# A refactor that drops a now-redundant call is not a regression:
replayagent eval $BASELINE --candidate $CANDIDATE --judge tools --tools-mode subset
# The right tool with the wrong arguments is a regression:
replayagent eval $BASELINE --candidate $CANDIDATE --judge tools --check-args
```

`--tools-mode` is `strict` (default), `unordered`, `subset`, or `superset`. The mode governs
the verdict: when the tools judge passes, its mode decides whether an added or dropped call
counts as a regression — with no tools judge selected, any tool-call change still fails.

## Examples

Runnable scripts live in [`examples/`](https://github.com/RuthvikBathala/replayagent/tree/main/examples).
All of them run offline with no API key:

- `openai_agent.py`: a tool-calling OpenAI SDK agent that skips its tool after a model swap, and gets caught (`--live` uses the real API)
- `langgraph_agent.py`: the same regression in a LangGraph agent loop (`pip install "replayagent-eval[langgraph]"`)
- `promptfoo/`: import a Promptfoo suite and check an agent against the imported cases
- `pytest_snapshot/`: snapshot-style trajectory tests with the `agent_snapshot` fixture and committed baselines

## How it compares

replayagent does one job: it catches an agent that now takes a different path,
in CI, with no account or hosted service. The bigger tools do more, and
several work well alongside it.

| | Records and replays a run on a new model | Tool-call checks | pytest | Needs an account |
|---|---|---|---|---|
| **replayagent** | Yes, as local JSONL | strict / unordered / subset / superset, with arguments; LLM judge over the whole path | `agent_snapshot` fixture with committed baselines | No |
| [Promptfoo](https://www.promptfoo.dev/docs/guides/trace-based-agent-evals/) | Re-runs a YAML suite against each provider | `trajectory:tool-sequence` and `trajectory:tool-args-match`, read from OpenTelemetry traces | Its own CLI | No |
| [DeepEval](https://deepeval.com/docs/metrics-tool-correctness) | No, you build the test cases | `ToolCorrectnessMetric`: names, with optional order and arguments | `assert_test` with `deepeval test run` | No (cloud reports optional) |
| [LangSmith](https://docs.langchain.com/langsmith/pytest) | Datasets and experiments in the hosted app | Through evaluators such as agentevals | `@pytest.mark.langsmith`, synced to LangSmith | Yes, for tracking |
| [agentevals](https://github.com/langchain-ai/agentevals) | No, you supply the trajectories | strict / unordered / subset / superset; LLM judge | Use inside your own tests | No |

Two things only replayagent does today: it imports a Promptfoo suite as
regression cases, and it clusters production-trace failures into draft cases
for review. Its tool-match modes follow agentevals, so the two agree on what
`subset` and `superset` mean.

## Architecture

```
src/replayagent/
├── trajectory.py   # Pydantic schema: Trajectory, Step, StepType
├── recorder.py     # Recorder (context manager + decorator), JSONL store, load/list
├── replay.py       # Re-execute an agent fn against recorded inputs
├── judges.py       # Pluggable judges: exact, contains, similarity, tools, llm
├── cases.py        # Regression cases: promote a run into a reusable test case
├── promptfoo_import.py # Import a Promptfoo suite as regression cases
├── ingest.py       # Production traces: ingest -> cluster failures -> draft cases
├── diff.py         # Step-by-step diff + regression verdict
├── testing.py      # assert_no_regression / assert_matches_case helpers
├── pytest_plugin.py # agent_snapshot fixture (auto-registered pytest plugin)
├── reporters.py    # terminal (rich) | JSON | JUnit XML | static HTML
├── cli.py          # typer CLI
└── adapters/
    ├── langgraph.py  # record compiled graph runs (optional dep)
    └── openai.py     # wrap chat.completions to auto-log llm_call steps (optional dep)
```

Trajectories are plain JSONL — one header line plus one line per step — so they're
diffable, greppable, and version-controllable. Adapters are import-guarded: the core
has four small dependencies (`pydantic`, `typer`, `rich`, `pyyaml`) and never imports
a framework or LLM SDK unless you use that adapter.

### LangGraph adapter

```python
from replayagent import record
from replayagent.adapters.langgraph import record_langgraph_run  # pip install replayagent-eval[langgraph]

with record("my-graph", model="gpt-4o") as rec:
    record_langgraph_run(graph, {"messages": [("user", "hi")]}, rec)
```

### OpenAI adapter

```python
import openai
from replayagent import record
from replayagent.adapters.openai import RecordedOpenAIClient  # pip install replayagent-eval[openai]

with record("my-agent", model="gpt-4o-mini") as rec:
    client = RecordedOpenAIClient(openai.OpenAI(), rec)
    client.chat.completions.create(model="gpt-4o-mini", messages=[...])  # auto-logged
```

## Hosted service (local MVP)

A multi-tenant hosted version lives in `src/replayagent/hosted/`: an
stdlib-only HTTP service where tenants submit trajectories with an API key,
store them per tenant in SQLite, and fetch diff/regression reports computed
by the core engine. Run it locally with
`REPLAYAGENT_HOSTED_ADMIN_KEY=dev-admin python -m replayagent.hosted`.
See [HOSTED_NOTES.md](https://github.com/RuthvikBathala/replayagent/blob/main/HOSTED_NOTES.md) for the API, design, and what is
still missing before a real launch. Not deployed anywhere.

## Roadmap

- Deterministic tool mocking during replay (serve recorded tool results)
- Cost/latency tracking per run (token usage is already captured on steps)
- Web dashboard for browsing runs and diffs
- More adapters: CrewAI, LlamaIndex, Anthropic SDK

## Contributing

PRs welcome. Keep it dependency-light, typed, and tested:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
```

## License

MIT — see [LICENSE](https://github.com/RuthvikBathala/replayagent/blob/main/LICENSE).
