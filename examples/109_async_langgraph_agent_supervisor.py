"""Example 109: Async LangGraph Agent Supervisor.

This example demonstrates an asynchronous agent supervisor pattern using LangGraph.
The supervisor uses `init_chat_model` to create a provider-agnostic chat model,
routes tasks to specialized worker agents, and coordinates the overall workflow.
"""

# ---------------------------------------------------------------------------
# | #   | Example                          |
# |-----|----------------------------------|
# | 109 | Async LangGraph Agent Supervisor |
# ---------------------------------------------------------------------------

import asyncio
import os
from typing import List, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = init_chat_model(os.getenv("MODEL", "openai:gpt-4o"), temperature=0)
    return _llm


class AgentState(TypedDict):
    messages: List[BaseMessage]
    next: str
    remaining_steps: int


async def supervisor_node(state: AgentState) -> dict:
    if state["remaining_steps"] <= 0:
        return {"next": "FINISH", "remaining_steps": 0}

    llm = get_llm()
    system = SystemMessage(
        content=(
            "You are a supervisor agent. You have access to two specialized workers: "
            "worker_a and worker_b. Based on the user's request, decide which worker "
            "should handle the task. Respond with exactly one of the following tokens: "
            "worker_a, worker_b, or FINISH. If the task is complete or no worker is "
            "needed, respond with FINISH."
        )
    )
    response = await llm.ainvoke([system] + state["messages"])
    next_step = response.content.strip() if isinstance(response.content, str) else "FINISH"

    if next_step not in {"worker_a", "worker_b", "FINISH"}:
        next_step = "FINISH"

    return {
        "next": next_step,
        "remaining_steps": state["remaining_steps"] - 1,
    }


async def worker_a(state: AgentState) -> dict:
    result = "Worker A has processed the request. It performed task A."
    new_message = AIMessage(content=result)
    return {"messages": state["messages"] + [new_message]}


async def worker_b(state: AgentState) -> dict:
    result = "Worker B has processed the request. It performed task B."
    new_message = AIMessage(content=result)
    return {"messages": state["messages"] + [new_message]}


def route_to_worker(state: AgentState) -> str:
    return state["next"]


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("worker_a", worker_a)
    graph.add_node("worker_b", worker_b)
    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_to_worker,
        {
            "worker_a": "worker_a",
            "worker_b": "worker_b",
            "FINISH": END,
        },
    )
    graph.add_edge("worker_a", "supervisor")
    graph.add_edge("worker_b", "supervisor")
    return graph


async def run_example() -> None:
    graph = build_graph()
    app = graph.compile()

    initial_state: AgentState = {
        "messages": [
            HumanMessage(content="Please perform task A and then summarize the result.")
        ],
        "next": "",
        "remaining_steps": 5,
    }

    result = await app.ainvoke(initial_state)
    print("Final messages:")
    for message in result["messages"]:
        print(f"{message.type}: {message.content}")


def main() -> None:
    asyncio.run(run_example())


if __name__ == "__main__":
    main()
