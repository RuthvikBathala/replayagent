"""Import a Promptfoo suite, run the agent on each case, and check it.

    pip install replayagent-eval
    python examples/promptfoo/check_imported_cases.py

The deterministic assertions in this suite (contains, icontains,
not-contains) need no API key. An ``llm-rubric`` assertion would need
OPENAI_API_KEY or ANTHROPIC_API_KEY when the case is checked.
"""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from support_agent import support_agent  # noqa: E402

from replayagent import import_promptfoo_config, record  # noqa: E402
from replayagent.testing import AgentRegression, assert_matches_case  # noqa: E402


def main() -> int:
    cases_dir = Path(tempfile.mkdtemp()) / "cases"
    result = import_promptfoo_config(HERE / "promptfooconfig.yaml", cases_dir=cases_dir)
    print(f"imported {len(result.imported)} cases")
    failures = 0
    for case in result.imported:
        with record("support-agent", model="router-v1", input=case.input, autosave=False) as rec:
            support_agent(case.input, rec)
        try:
            assert_matches_case(case, rec.trajectory)
            print(f"PASS {case.input['query']}")
        except AgentRegression as exc:
            failures += 1
            print(f"FAIL {case.input['query']}\n{exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
