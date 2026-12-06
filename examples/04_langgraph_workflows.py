"""LangGraph workflow example.

This module demonstrates a LangGraph workflow with an explicit state schema
defined as a TypedDict. The state is a dictionary that is passed between nodes.
Each node returns a partial dictionary of updates, which LangGraph merges into
the current state, allowing subsequent nodes to access the accumulated data.

State schema:
- query: The user's input question (required).
- answer: The final generated answer (optional, defaults to empty string).
- steps: A list of strings recording the intermediate processing steps.

The `steps` field uses an `Annotated` type with `operator.add` as a reducer. This
means that whenever a node returns a list of new steps, LangGraph automatically
appends them to the existing list, eliminating the need for manual concatenation
inside each node. This makes the workflow easier to follow because each node only
declares the new steps it contributes.

Nodes update state by returning a dictionary with only the keys they modify.
For example, the retrieve node records a retrieval step, while the generate node
uses the accumulated state to produce the final answer.

Conditional transitions are handled by a single `route_after_node` function.
This function receives the current state and the name of the node that just
executed, and returns the next node name. The workflow includes two conditional
edges that use this function. The first occurs after retrieval: if the query
contains the word "summary", it routes to a summarize node; otherwise it
continues to the generate node. The second occurs after generation: if the query
contains the word "complex", the answer is routed to a refine node for additional
processing; otherwise the workflow terminates. Centralizing the routing logic in
one function makes the conditional transitions easier to inspect and modify.

The `build_graph()` function compiles the workflow into a reusable graph object,
and the `WorkflowState` TypedDict provides an explicit state schema that can be
instantiated and tested independently.
"""

from functools import partial
from operator import add
from typing import Annotated, List, NotRequired, TypedDict

from langgraph.graph import StateGraph, END


class WorkflowState(TypedDict):
    """State schema for the workflow."""
    query: str
    answer: NotRequired[str]
    steps: Annotated[List[str], add]


class WorkflowStateUpdate(TypedDict, total=False):
    """Partial state update returned by nodes."""
    answer: str
    steps: List[str]


def retrieve_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Simulate document retrieval and record a step."""
    return {"steps": [f"Retrieved documents for: {state['query']}"]}


def generate_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Generate an answer based on the current state."""
    return {
        "answer": f"Answer to '{state['query']}'",
        "steps": ["Generated answer"],
    }


def summarize_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Generate a concise summary instead of a full answer."""
    return {
        "answer": f"Summary of '{state['query']}'",
        "steps": ["Summarized query"],
    }


def refine_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Refine the answer by appending a marker and recording the step."""
    return {
        "answer": state.get("answer", "") + " (refined)",
        "steps": ["Refined answer"],
    }


def route_after_node(state: WorkflowState, node: str) -> str:
    """Return the next node to transition to after a given node."""
    if node == "retrieve":
        if "summary" in state["query"].lower():
            return "summarize"
        return "generate"

    if node == "generate":
        if "complex" in state["query"].lower():
            return "refine"
        return "end"

    raise ValueError(f"Unknown node for routing: {node}")


def build_graph():
    """Build and compile the LangGraph workflow."""
    graph = StateGraph(WorkflowState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("refine", refine_node)

    graph.set_entry_point("retrieve")

    # Conditional edge from retrieve to either summarize or generate.
    graph.add_conditional_edges(
        "retrieve",
        partial(route_after_node, node="retrieve"),
        {
            "summarize": "summarize",
            "generate": "generate",
        },
    )

    # Conditional edge from generate to either refine or END.
    graph.add_conditional_edges(
        "generate",
        partial(route_after_node, node="generate"),
        {
            "refine": "refine",
            "end": END,
        },
    )

    graph.add_edge("summarize", END)
    graph.add_edge("refine", END)

    return graph.compile()


def main():
    """Run the example workflow."""
    app = build_graph()

    # Simple query: retrieve -> generate -> end.
    result = app.invoke({"query": "What is LangGraph?", "steps": []})
    print(result["answer"])
    print("Steps:")
    for step in result["steps"]:
        print(f"- {step}")

    # Complex query: retrieve -> generate -> refine -> end.
    result_complex = app.invoke({"query": "Explain complex workflows", "steps": []})
    print("\nSecond run (complex query):")
    print(result_complex["answer"])
    print("Steps:")
    for step in result_complex["steps"]:
        print(f"- {step}")

    # Summary query: retrieve -> summarize -> end.
    result_summary = app.invoke({"query": "Give a summary of LangGraph", "steps": []})
    print("\nThird run (summary query):")
    print(result_summary["answer"])
    print("Steps:")
    for step in result_summary["steps"]:
        print(f"- {step}")


if __name__ == "__main__":
    main()
