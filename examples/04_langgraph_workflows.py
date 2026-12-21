"""
LangGraph Workflows Example: State Routing and Schema Clarification

This example demonstrates the conditional edge pattern in LangGraph:
a node returns a routing decision based on the current state, and the
graph dispatches to one of several downstream nodes. Two conditional
edges are shown: one for input validation and one for classification.

The workflow operates over a shared state dictionary defined by
`GraphState`. The state flows through a sequence of nodes:

1. `process`: Applies simple text transformation and stores the result
   in `processed_text`.
2. `validate`: Checks if the original input contains the word "error"
   (case-insensitive). Sets `is_valid` accordingly.
3. `classify`: Simulates a classification step and sets `classification`
   to a literal among `"positive"`, `"negative"`, or `"neutral"`.
4. `positive_handler`, `negative_handler`, `neutral_handler`: Each
   generates a final output based on the classification.
5. `error_handler`: Produces an error message if validation fails.

Conditional routing is performed after `validate` (based on `is_valid`)
and after `classify` (based on `classification`). The graph terminates
when any of the handler nodes or the error handler reach `END`.

The state schema is defined by the `GraphState` TypedDict, which ensures
consistent key names and types across all nodes.

The graph is constructed and compiled by the `build_workflow_graph`
function. The returned compiled graph can be invoked with a dictionary
containing the required `input_text` key.

State diagram:

    [start]
       |
       v
    process
       |
       v
    validate
       |
       +------------------+
       |                  |
   is_valid=True     is_valid=False
       |                  |
       v                  v
    classify        error_handler
       |                  |
       +--------+         |
       |        |         |
       v        v         v
 positive  negative  neutral
 handler   handler   handler
       |        |         |
       +--------+---------+
       |
       v
     [end]
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END


class GraphState(TypedDict):
    """
    The state schema for the workflow.

    Attributes:
        input_text: The original input string.
        processed_text: The text after initial processing.
        is_valid: Whether the input passed validation.
        classification: The category determined by the router.
        final_output: The final result.
    """
    input_text: str
    processed_text: str
    is_valid: bool
    classification: Literal["positive", "negative", "neutral"]
    final_output: str


CLASSIFICATION_ROUTES = {
    "positive": "positive_handler",
    "negative": "negative_handler",
    "neutral": "neutral_handler",
}


def _is_valid_input(input_text: str) -> bool:
    """Return True when the input does not contain the word "error"."""
    return "error" not in input_text.lower()


def process_node(state: GraphState) -> dict:
    """Simulate text processing."""
    return {"processed_text": f"Processed: {state['input_text']}"}


def validate_node(state: GraphState) -> dict:
    """
    Validate the original input text and set a flag for routing.

    The validation is intentionally simple: input containing the word
    "error" (case-insensitive) is considered invalid. This demonstrates
    how a state field can drive a conditional edge.
    """
    return {"is_valid": _is_valid_input(state["input_text"])}


def route_validation(state: GraphState) -> Literal["classify", "error_handler"]:
    """
    State-routing helper: determines whether to continue to classification
    or stop with an error.

    Args:
        state: The current graph state.

    Returns:
        The name of the next node to route to.
    """
    if state["is_valid"]:
        return "classify"
    return "error_handler"


def classify_node(state: GraphState) -> dict:
    """Simulate classification."""
    # Placeholder classification logic
    return {"classification": "positive"}


def route_node(state: GraphState) -> Literal["positive_handler", "negative_handler", "neutral_handler"]:
    """
    State-routing helper: determines the next node based on the classification.

    Args:
        state: The current graph state.

    Returns:
        The name of the next node to route to.
    """
    return CLASSIFICATION_ROUTES[state["classification"]]


def positive_handler(state: GraphState) -> dict:
    """Handle positive classification."""
    return {"final_output": f"Positive response for: {state['processed_text']}"}


def negative_handler(state: GraphState) -> dict:
    """Handle negative classification."""
    return {"final_output": f"Negative response for: {state['processed_text']}"}


def neutral_handler(state: GraphState) -> dict:
    """Handle neutral classification."""
    return {"final_output": f"Neutral response for: {state['processed_text']}"}


def error_handler(state: GraphState) -> dict:
    """Handle invalid input."""
    return {"final_output": "Invalid input."}


def build_workflow_graph():
    """
    Construct and compile the LangGraph state graph.

    Returns:
        A compiled graph application ready for invocation.
    """
    # State diagram:
    # [start] -> process -> validate -> classify -> {positive, negative, neutral}_handler -> [end]
    #                        |
    #                        +--> error_handler -> [end]

    workflow = StateGraph(GraphState)

    # Add nodes
    workflow.add_node("process", process_node)
    workflow.add_node("validate", validate_node)
    workflow.add_node("classify", classify_node)
    workflow.add_node("positive_handler", positive_handler)
    workflow.add_node("negative_handler", negative_handler)
    workflow.add_node("neutral_handler", neutral_handler)
    workflow.add_node("error_handler", error_handler)

    # Add edges
    workflow.set_entry_point("process")
    workflow.add_edge("process", "validate")

    # Conditional edge based on validation state
    workflow.add_conditional_edges(
        "validate",
        route_validation,
        {
            "classify": "classify",
            "error_handler": "error_handler",
        },
    )

    # Conditional edge based on classification state
    workflow.add_conditional_edges(
        "classify",
        route_node,
        {
            "positive_handler": "positive_handler",
            "negative_handler": "negative_handler",
            "neutral_handler": "neutral_handler",
        },
    )

    # Terminating edges
    workflow.add_edge("positive_handler", END)
    workflow.add_edge("negative_handler", END)
    workflow.add_edge("neutral_handler", END)
    workflow.add_edge("error_handler", END)

    return workflow.compile()


app = build_workflow_graph()

if __name__ == "__main__":
    # Valid input
    result = app.invoke({"input_text": "This is a test."})
    print("Valid input result:")
    print(result)

    # Invalid input
    result = app.invoke({"input_text": "This is an error."})
    print("\nInvalid input result:")
    print(result)
