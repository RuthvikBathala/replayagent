"""A LangGraph tool-calling agent, recorded and replayed with replayagent.

The graph is the standard agent loop: a model node that may request tool
calls, a ToolNode that runs them, and an edge back to the model. The model
node here is scripted, so the example runs offline with no API key: version
1 looks the order up, version 2 answers from memory. Swap ``scripted_model``
for a real chat model (``ChatOpenAI(...).bind_tools(TOOLS)``) to try it
on your own agent.

    pip install "replayagent-eval[langgraph]"
    python examples/langgraph_agent.py
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from replayagent import Recorder, diff_trajectories, record, replay
from replayagent.adapters.langgraph import record_langgraph_run
from replayagent.judges import ExactMatchJudge, ToolCallJudge


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's shipping status by order id."""
    return {"A1001": "shipped, arriving Thursday"}.get(order_id, "not found")


TOOLS = [lookup_order]


def scripted_model(version: str):
    """Stand-in for a chat model with tools bound. v2 skips the tool."""

    def model_node(state: MessagesState) -> dict[str, Any]:
        last = state["messages"][-1]
        if isinstance(last, ToolMessage):
            reply = AIMessage(content=f"Order A1001 is {last.content}.")
        elif version == "v1":
            reply = AIMessage(
                content="",
                tool_calls=[{"name": "lookup_order", "args": {"order_id": "A1001"}, "id": "c1"}],
            )
        else:
            reply = AIMessage(content="Your order is on its way and should arrive soon!")
        return {"messages": [reply]}

    return model_node


def build_graph(version: str) -> Any:
    graph = StateGraph(MessagesState)
    graph.add_node("agent", scripted_model(version))
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_graph(version: str):
    graph = build_graph(version)

    def agent_fn(input_data: dict[str, Any], rec: Recorder) -> Any:
        messages = {"messages": [("user", input_data["query"])]}
        return record_langgraph_run(graph, messages, rec)

    return agent_fn


def main() -> int:
    query = {"query": "Where is my order A1001?"}

    with record("langgraph-support", model="agent-v1", input=query) as rec:
        run_graph("v1")(query, rec)
    baseline = rec.trajectory

    candidate = replay(baseline, run_graph("v2"), model="agent-v2")

    diff = diff_trajectories(baseline, candidate, judges=[ExactMatchJudge(), ToolCallJudge()])
    for label, traj in (("baseline", baseline), ("candidate", candidate)):
        print(f"{label:<9} {traj.run_id}  {traj.model:<9} tools={traj.tool_call_names()}")
        print(f"          answer: {traj.final_answer()!r}")
    for result in diff.judge_results:
        print(f"  {'PASS' if result.passed else 'FAIL'}  {result.judge}: {result.reason}")
    print(f"regression: {diff.is_regression}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
