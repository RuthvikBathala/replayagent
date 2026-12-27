# Moving off OpenAI Evals: check your agent's tool calls, not just its answers

OpenAI shut down its hosted Evals (dashboard, API and graders) on
30 November 2026 and points teams to Promptfoo. If you rebuilt your evals as a
`promptfooconfig.yaml`, those tests check what the model *says*. For an agent,
that misses most of what breaks on a model upgrade: which tools it calls, in
what order, and with which arguments.

replayagent imports the Promptfoo suite you already have, keeps every
assertion's meaning, and adds trajectory checks on top.

## 1. Install

```bash
pip install replayagent-eval
```

The import name and CLI command are `replayagent`.

## 2. Import your Promptfoo suite

```bash
replayagent import-promptfoo promptfooconfig.yaml
replayagent cases
```

Each Promptfoo test becomes a regression case under `.replayagent/cases/`:

- `vars` become the case input.
- Deterministic assertions (`equals`, `contains`, `icontains`, `not-contains`,
  `regex`, `contains-all`, `is-json`, ...) are checked directly, with their
  original meaning.
- `llm-rubric` assertions are graded by an LLM judge against the rubric text,
  and their `threshold` is kept. This needs `OPENAI_API_KEY` or
  `ANTHROPIC_API_KEY` when a case is checked; without one the assertion fails
  with that reason instead of passing.
- Assertions replayagent can't enforce yet (`similar`, `javascript`,
  `python`, ...) are reported at import and kept in the case metadata. A test
  with nothing enforceable is skipped and reported, never imported as a case
  that passes anything.

Re-importing the same file is safe: existing cases are reported, not duplicated.

## 3. Check your agent against the cases

From Python, run your agent on each case's input and check the trajectory:

```python
from replayagent import import_promptfoo_config, record
from replayagent.testing import assert_matches_case

result = import_promptfoo_config("promptfooconfig.yaml")
for case in result.imported:
    with record("support-agent", model="gpt-4o-mini", input=case.input) as rec:
        my_agent(case.input, rec)          # your agent, recording its steps
    assert_matches_case(case, rec.trajectory)  # raises AgentRegression on failure
```

Or from the CLI, against a recorded run:

```bash
replayagent eval-case <case-id> --candidate <run-id>   # exits 1 on failure
```

A runnable version of this, with no API key needed, is in
[`examples/promptfoo/`](../examples/promptfoo/).

## 4. Add the checks Promptfoo doesn't do

Your imported cases check answers. To catch tool-call regressions too, record a
known-good run once and snapshot-test it with the pytest plugin, which is
installed with replayagent:

```python
def test_password_reset(agent_snapshot):
    agent_snapshot(my_agent, {"query": "I forgot my password"}, model="gpt-4o-mini")
```

```bash
pytest --replayagent-update   # record the baseline once, then commit it
pytest                        # fails if the tool calls or the answer change
```

Pick how strict the tool check is with `tools_mode`: `strict` (same calls, same
order), `unordered`, `subset` (may drop calls, may not add any) or `superset`.
Add `check_arguments=True` to fail when the right tool is called with the wrong
arguments.

## 5. Run it in CI

```yaml
# .github/workflows/agent-eval.yml
- run: pip install replayagent-eval pytest
- run: pytest
```

When a model upgrade changes behaviour on purpose, re-record with
`pytest --replayagent-update` and review the snapshot diff in the pull request
like any other code change.
