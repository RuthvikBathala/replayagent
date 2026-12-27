"""A tool-calling support agent on the OpenAI SDK, caught regressing on a model swap.

The agent answers "where is my order?" by calling a ``lookup_order`` tool.
We record it on one model, replay the same input on a cheaper model, and
let replayagent diff the two runs. The cheaper model skips the tool and
guesses the answer, which is exactly the kind of silent break a model
upgrade causes.

Runs offline by default: a scripted stand-in for the OpenAI client plays
both models, so you need no API key and get the same result every time.

    python examples/openai_agent.py            # offline, no key needed
    python examples/openai_agent.py --live     # real API (pip install replayagent-eval[openai],
                                               # OPENAI_API_KEY set; results vary by model)

Runs are saved to ``.replayagent/runs/``, so afterwards you can open them
with the CLI, for example ``replayagent list``.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace
from typing import Any

from replayagent import Recorder, diff_trajectories, record, replay
from replayagent.adapters.openai import RecordedOpenAIClient
from replayagent.judges import ExactMatchJudge, ToolCallJudge

ORDERS = {"A1001": {"status": "shipped", "eta": "Thursday"}}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order's shipping status by order id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }
]

SYSTEM = "You are a support agent. Always look orders up with lookup_order before answering."


def lookup_order(order_id: str) -> dict[str, Any]:
    return ORDERS.get(order_id, {"status": "not found"})


def support_agent(input_data: dict[str, Any], recorder: Recorder, client: Any, model: str) -> str:
    """A minimal tool-calling loop. The adapter records every LLM call and tool call."""
    llm = RecordedOpenAIClient(client, recorder)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": input_data["query"]},
    ]
    for _ in range(5):
        response = llm.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        message = response.choices[0].message
        if not message.tool_calls:
            recorder.final_answer(message.content)
            return message.content
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in message.tool_calls
                ],
            }
        )
        for tc in message.tool_calls:
            result = lookup_order(**json.loads(tc.function.arguments))
            recorder.tool_result(name=tc.function.name, result=result)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
    recorder.final_answer("Sorry, I couldn't finish that.")
    return "Sorry, I couldn't finish that."


# -- offline stand-in for openai.OpenAI() -------------------------------------


class ScriptedOpenAI:
    """Mimics the parts of the OpenAI client the agent uses, per model.

    ``gpt-4o`` follows the system prompt and calls the tool. ``gpt-4o-mini``
    skips the tool and guesses, which is the regression we want to catch.
    """

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        used_tool = any(m["role"] == "tool" for m in messages)
        if model == "gpt-4o" and not used_tool:
            call = SimpleNamespace(
                id="call_1",
                type="function",
                function=SimpleNamespace(name="lookup_order", arguments='{"order_id": "A1001"}'),
            )
            return _response(model, content=None, tool_calls=[call])
        if used_tool:
            return _response(model, content="Order A1001 has shipped and should arrive Thursday.")
        return _response(model, content="Your order is on its way and should arrive soon!")


def _response(model: str, content: str | None, tool_calls: list[Any] | None = None) -> Any:
    message = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    usage = SimpleNamespace(prompt_tokens=42, completion_tokens=12, total_tokens=54)
    choice = SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="Call the real OpenAI API.")
    parser.add_argument("--baseline-model", default="gpt-4o")
    parser.add_argument("--candidate-model", default="gpt-4o-mini")
    args = parser.parse_args()

    if args.live:
        import openai  # pip install replayagent-eval[openai]

        client: Any = openai.OpenAI()
    else:
        client = ScriptedOpenAI()

    query = {"query": "Where is my order A1001?"}

    # 1. Record a baseline run.
    with record("support-agent", model=args.baseline_model, input=query) as rec:
        support_agent(query, rec, client, args.baseline_model)
    baseline = rec.trajectory

    # 2. Replay the same input on the candidate model.
    candidate = replay(
        baseline,
        lambda inp, r: support_agent(inp, r, client, args.candidate_model),
        model=args.candidate_model,
    )

    # 3. Diff and judge.
    diff = diff_trajectories(baseline, candidate, judges=[ExactMatchJudge(), ToolCallJudge()])
    for label, traj in (("baseline", baseline), ("candidate", candidate)):
        print(f"{label:<9} {traj.run_id}  {traj.model:<12} tools={traj.tool_call_names()}")
    for result in diff.judge_results:
        print(f"  {'PASS' if result.passed else 'FAIL'}  {result.judge}: {result.reason}")
    print(f"regression: {diff.is_regression}")
    print(
        f"\nOpen the diff in a browser:\n  replayagent report {baseline.run_id} "
        f"--candidate {candidate.run_id} --format html -o report.html"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
