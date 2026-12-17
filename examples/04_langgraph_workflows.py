"""
LangGraph Workflows Example: State Routing and Schema Clarification
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END


class GraphState(TypedDict):
    """
    The state schema for the workflow.

    Attributes:
        input_text: The original input string.
        processed_text: The text after initial processing.
        classification: The category determined by the router.
        final_output: The final result.
    """
    input_text: str
    processed_text: str
    classification: Literal["positive", "negative", "neutral"]
    final_output: str


def process_node(state: GraphState) -> dict:
    """Simulate text processing."""
    return {"processed_text": f"Processed: {state['input_text']}"}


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
    return state["classification"] + "_handler"


def positive_handler(state: GraphState) -> dict:
    """Handle positive classification."""
    return {"final_output": f"Positive response for: {state['processed_text']}"}


def negative_handler(state: GraphState) -> dict:
    """Handle negative classification."""
    return {"final_output": f"Negative response for: {state['processed_text']}"}


def neutral_handler(state: GraphState) -> dict:
    """Handle neutral classification."""
    return {"final_output": f"Neutral response for: {state['processed_text']}"}


# Build the graph
workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("process", process_node)
workflow.add_node("classify", classify_node)
workflow.add_node("positive_handler", positive_handler)
workflow.add_node("negative_handler", negative_handler)
workflow.add_node("neutral_handler", neutral_handler)

# Add edges
workflow.set_entry_point("process")
workflow.add_edge("process", "classify")
workflow.add_conditional_edges(
    "classify",
    route_node,
    {
        "positive_handler": "positive_handler",
        "negative_handler": "negative_handler",
        "neutral_handler": "neutral_handler",
    },
)
workflow.add_edge("positive_handler", END)
workflow.add_edge("negative_handler", END)
workflow.add_edge("neutral_handler", END)

# Compile the graph
app = workflow.compile()

if __name__ == "__main__":
    result = app.invoke({"input_text": "This is a test."})
    print(result)
