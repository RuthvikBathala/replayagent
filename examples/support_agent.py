"""A tiny, offline support agent used by the examples.

It needs no API key: a keyword router stands in for the LLM, so the
examples run anywhere. Swap ``plan_tools`` for a real model call (and use
``replayagent.adapters.openai`` or ``replayagent.adapters.langgraph`` to
record it) when you try replayagent on your own agent.
"""

from __future__ import annotations

from replayagent import Recorder

USERS = {"amy@example.com": {"id": "u_1", "plan": "pro"}}


def plan_tools(query: str) -> list[str]:
    q = query.lower()
    if "password" in q:
        return ["lookup_user", "send_reset_link"]
    if "refund" in q:
        return ["lookup_user", "check_refund_status"]
    return ["search_help_center"]


def run_tool(name: str, query: str) -> dict:
    if name == "lookup_user":
        return USERS["amy@example.com"]
    if name == "send_reset_link":
        return {"sent": True}
    if name == "check_refund_status":
        return {"status": "pending"}
    return {"articles": [f"How to: {query}"]}


def support_agent(input_data: dict, rec: Recorder) -> str:
    """Agent function in the shape replayagent expects: (input, recorder)."""
    query = str(input_data["query"])
    tools = plan_tools(query)
    rec.llm_call(
        messages=[{"role": "user", "content": query}],
        response=f"plan: {', '.join(tools)}",
        model=rec.model,
    )
    results = {}
    for tool in tools:
        rec.tool_call(name=tool, arguments={"query": query})
        results[tool] = run_tool(tool, query)
        rec.tool_result(name=tool, result=results[tool])
    if "send_reset_link" in results:
        answer = "I've sent a password reset link to your email."
    elif "check_refund_status" in results:
        answer = "Your refund is still pending."
    else:
        answer = "Here's a help article that should answer that."
    rec.final_answer(answer)
    return answer
