"""LangGraph workflow example.

This module demonstrates a LangGraph workflow with an explicit state schema
defined as a TypedDict. The state is a dictionary that is passed between nodes.
Each node returns a partial dictionary of updates, which LangGraph merges into
the current state, allowing subsequent nodes to access the accumulated data.

State Schema
------------
The state is defined by the ``WorkflowState`` TypedDict, which includes:

- ``query``: The user's input question (required).
- ``answer``: The final generated answer (optional, defaults to empty string).
- ``steps``: A list of strings recording the intermediate processing steps.

The ``steps`` field uses an ``Annotated`` type with ``operator.add`` as a reducer. This
means that whenever a node returns a list of new steps, LangGraph automatically
appends them to the existing list, eliminating the need for manual concatenation
inside each node. This makes the workflow easier to follow because each node only
declares the new steps it contributes.

Nodes update state by returning a dictionary with only the keys they modify.
For example, the retrieve node records a retrieval step, while the generate node
uses the accumulated state to produce the final answer. To make this contract
explicit, the module defines a ``WorkflowStateUpdate`` TypedDict that represents
the shape of a partial update. Nodes are expected to return values of this type,
and the helper function ``make_state_update`` centralizes the construction of
these updates. This reduces duplication and makes it clear which fields a node
intends to change.

Conditional transitions are handled by a single ``route_after_node`` function.
This function receives the current state and the name of the node that just
executed, and returns the next node name. The workflow includes two conditional
edges that use this function. The first occurs after retrieval: if the query
contains the word "summary", it routes to a summarize node; otherwise it
continues to the generate node. The second occurs after generation: if the query
contains the word "complex", the answer is routed to a refine node for additional
processing; otherwise the workflow terminates. Centralizing the routing logic in
one function makes the conditional transitions easier to inspect and modify.

The graph construction is split into two layers. The ``_add_nodes_and_edges``
helper takes an empty ``StateGraph`` instance and registers all nodes, the entry
point, and all conditional and unconditional edges. The ``create_graph``
function creates the ``StateGraph`` and delegates the configuration to this
helper. This separation makes it easier to test the graph topology independently
and to reuse the same node and edge setup with different graph instances. The
``build_graph`` function compiles the graph produced by ``create_graph`` into a
reusable object. The ``WorkflowState`` TypedDict provides an explicit state
schema that can be instantiated and tested independently.

State Flow Through Nodes
------------------------
1. **retrieve**: Receives the initial state with the ``query``. It does not modify
   the ``answer`` field; it only appends a step indicating that retrieval occurred.
   The updated state now contains the original query and a steps list with one entry.

2. **generate**: Receives the state after retrieval. It uses the ``query`` to produce
   an ``answer`` and appends a step for generation. The state now has both ``query``,
   ``answer``, and two steps.

3. **summarize** (alternative to generate): Receives the state after retrieval.
   It produces a concise ``answer`` and appends a step for summarization. The state
   ends with the query, a summary answer, and the retrieval + summarization steps.

4. **refine** (alternative to generate): Receives the state after generation.
   It appends " (refined)" to the existing ``answer`` and adds a refinement step.
   The final state contains the refined answer and all steps accumulated so far.

Node Transitions
----------------
The graph is organized as follows:

- The workflow always starts at the ``retrieve`` node.
- After ``retrieve``, the ``route_after_node`` function checks whether the query
  contains the word "summary". If it does, the workflow transitions to
  ``summarize``; otherwise it transitions to ``generate``.
- After ``generate``, the same routing function checks whether the query contains
  the word "complex". If it does, the workflow transitions to ``refine``;
  otherwise it terminates.
- Both ``summarize`` and ``refine`` are terminal nodes and transition directly
  to ``END``.

The resulting topology can be represented as::

    retrieve
       |
       +-- "summary" in query --> summarize --> END
       |
       +-- otherwise ----------> generate
                                    |
                                    +-- "complex" in query --> refine --> END
                                    |
                                    +-- otherwise ----------> END

Node Roles
----------
- ``retrieve``: Simulates document retrieval and records a step.
- ``generate``: Generates an answer based on the query.
- ``summarize``: Produces a concise summary of the query.
- ``refine``: Refines an existing answer by appending a marker.

Partial Updates
---------------
The ``WorkflowStateUpdate`` TypedDict is a ``total=False`` dictionary that defines
which fields a node may modify. The ``make_state_update`` helper accepts a step
description and an optional answer, and returns a properly typed update. This
pattern keeps node implementations concise and ensures that the state transitions
remain predictable.
"""

from functools import partial
from operator import add
from typing import Annotated, List, NotRequired, TypedDict

from langgraph.graph import StateGraph, END


class WorkflowState(TypedDict):
    """State schema for the workflow.

    Attributes:
        query: The user's input question. This field is always present and is
            used by the nodes to generate responses or make routing decisions.
        answer: The final generated answer. This field is optional and is only
            populated by nodes that produce an answer (e.g., generate, summarize,
            refine). It defaults to an empty string when not set.
        steps: A list of strings that records each processing step performed by
            the nodes. The list grows as the workflow progresses, with each node
            appending its own step description. This field uses an Annotated
            reducer (``operator.add``) so that LangGraph automatically appends
            new items to the existing list without manual concatenation.
    """
    query: str
    answer: NotRequired[str]
    steps: Annotated[List[str], add]


class WorkflowStateUpdate(TypedDict, total=False):
    """Partial state update returned by nodes.

    Nodes return this type to specify which fields they want to modify in the
    current state. Only the fields included here are updated; others remain
    unchanged.

    Attributes:
        answer: A new answer string to replace the current one (if any).
        steps: A list of new step strings to append to the existing steps list.
    """
    answer: str
    steps: List[str]


def make_state_update(step: str, answer: str | None = None) -> WorkflowStateUpdate:
    """Construct a partial state update.

    This helper centralizes the creation of node return values. It always
    includes a single new step, and optionally a new answer. Using this function
    reduces duplication and improves readability by making the intent of each
    node explicit.

    Args:
        step: A string describing the processing step to append.
        answer: An optional new answer string. If provided, it will be included
            in the update.

    Returns:
        A ``WorkflowStateUpdate`` dictionary containing the step and, if given,
        the answer.
    """
    update: WorkflowStateUpdate = {"steps": [step]}
    if answer is not None:
        update["answer"] = answer
    return update


def retrieve_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Simulate document retrieval and record a step.

    This node receives the initial state containing the ``query``. It does not
    generate an answer; it only appends a step to the ``steps`` list. The state
    after this node contains the original query and a single step describing
    the retrieval action.

    Args:
        state: The current workflow state. The ``query`` field is used to
            construct the step description.

    Returns:
        A ``WorkflowStateUpdate`` containing a single step that records the
        retrieval action.
    """
    return make_state_update(f"Retrieved documents for: {state['query']}")


def generate_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Generate an answer based on the current state.

    This node is reached after retrieval (or when the query does not request a
    summary). It uses the ``query`` to construct an ``answer`` and appends a step
    for generation. The state after this node contains the query, the generated
    answer, and the steps accumulated so far (retrieval + generation).

    Args:
        state: The current workflow state. The ``query`` field is used to
            construct the answer.

    Returns:
        A ``WorkflowStateUpdate`` containing the generated answer and a step
        describing the generation action.
    """
    return make_state_update(
        "Generated answer",
        answer=f"Answer to '{state['query']}'",
    )


def summarize_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Generate a concise summary instead of a full answer.

    This node is reached after retrieval when the query contains the word
    "summary". It produces a short ``answer`` and appends a step for summarization.
    The state after this node contains the query, the summary answer, and the
    retrieval + summarization steps. This is a terminal node.

    Args:
        state: The current workflow state. The ``query`` field is used to
            construct the summary.

    Returns:
        A ``WorkflowStateUpdate`` containing the summary answer and a step
        describing the summarization action.
    """
    return make_state_update(
        "Summarized query",
        answer=f"Summary of '{state['query']}'",
    )


def refine_node(state: WorkflowState) -> WorkflowStateUpdate:
    """Refine the answer by appending a marker and recording the step.

    This node is reached after generation when the query contains the word
    "complex". It takes the existing ``answer`` (if any), appends " (refined)",
    and adds a refinement step. The final state contains the refined answer and
    all steps accumulated so far (retrieval, generation, refinement). This is a
    terminal node.

    Args:
        state: The current workflow state. The ``answer`` field is read and
            modified; if it is not present, an empty string is used as the base.

    Returns:
        A ``WorkflowStateUpdate`` containing the refined answer and a step
        describing the refinement action.
    """
    return make_state_update(
        "Refined answer",
        answer=state.get("answer", "") + " (refined)",
    )


def route_after_node(state: WorkflowState, node: str) -> str:
    """Return the next node to transition to after a given node.

    This function centralizes all conditional routing logic. It inspects the
    current ``state`` and the name of the node that just executed, then returns
    the name of the next node or the special END marker.

    - After "retrieve": if the query contains "summary", route to "summarize";
      otherwise route to "generate".
    - After "generate": if the query contains "complex", route to "refine";
      otherwise route to END.

    Args:
        state: The current workflow state. The ``query`` field is inspected for
            routing decisions.
        node: The name of the node that just executed. Must be either
            "retrieve" or "generate".

    Returns:
        The name of the next node, or "end" to indicate the workflow should
        terminate.

    Raises:
        ValueError: If ``node`` is not one of the supported routing points.
    """
    if node == "retrieve":
        if "summary" in state["query"].lower():
            return "summarize"
        return "generate"

    if node == "generate":
        if "complex" in state["query"].lower():
            return "refine"
        return "end"

    raise ValueError(f"Unknown node for routing: {node}")


def _add_nodes_and_edges(graph: StateGraph) -> None:
    """Register all nodes and edges on a state graph.

    This helper encapsulates the complete graph topology for the workflow. It
    adds the four processing nodes, sets the entry point to "retrieve", and
    configures all conditional and unconditional edges. The graph is mutated in
    place and no value is returned.

    The edge configuration is as follows:

    - From "retrieve", a conditional edge uses ``route_after_node`` with the
      node argument fixed to "retrieve". The possible targets are "summarize"
      and "generate".
    - From "generate", a conditional edge uses ``route_after_node`` with the
      node argument fixed to "generate". The possible targets are "refine" and
      "end", where "end" is mapped to the ``END`` sentinel.
    - Both "summarize" and "refine" have unconditional edges to ``END``.

    Args:
        graph: An empty ``StateGraph`` instance configured with the
            ``WorkflowState`` schema. The graph is modified in place.
    """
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


def create_graph() -> "StateGraph":
    """Create the LangGraph state graph without compiling it.

    This helper constructs a new ``StateGraph`` using the ``WorkflowState``
    schema and then delegates the node and edge configuration to
    ``_add_nodes_and_edges``. The resulting uncompiled graph can be inspected,
    visualized, or compiled later with :meth:`compile`.

    Returns:
        An uncompiled ``StateGraph`` instance configured with all nodes and edges.
    """
    graph = StateGraph(WorkflowState)
    _add_nodes_and_edges(graph)
    return graph


def build_graph() -> "CompiledStateGraph":
    """Build and compile the LangGraph workflow.

    This function uses :func:`create_graph` to construct the state graph and
    then compiles it for invocation. The compiled graph can be invoked with a
    dictionary matching the ``WorkflowState`` schema.

    The state flow is as follows:
    - Entry: "retrieve" node.
    - From "retrieve", a conditional edge routes to either "summarize" or
      "generate" based on the query content.
    - From "generate", a conditional edge routes to either "refine" or END.
    - "summarize" and "refine" are terminal nodes that directly connect to END.

    Returns:
        A compiled LangGraph state graph ready to be invoked.
    """
    return create_graph().compile()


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
