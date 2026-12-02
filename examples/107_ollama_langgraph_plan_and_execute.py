"""Example 107: Ollama LangGraph Plan and Execute.

This example demonstrates a plan-and-execute workflow built with LangGraph and
Ollama. The workflow uses a provider-agnostic chat model via `init_chat_model`
to generate a plan, execute each step, and assemble a final answer.

The graph consists of four nodes:
- plan: generates a list of steps from the user query.
- execute: runs a single step using the language model.
- router: decides whether more steps remain or the workflow is complete.
- finalize: combines all step responses into a final answer.

The example uses Ollama as the model provider. Ensure the Ollama server is
running locally and that a model such as `llama3.1` is available. The model
name can be changed by setting the `OLLAMA_MODEL` environment variable.
"""

import json
import os
from typing import List, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------


class PlanExecuteState(TypedDict):
    """State for the plan-and-execute workflow."""

    query: str
    steps: List[str]
    current_step: int
    responses: List[str]
    final_answer: str


# ---------------------------------------------------------------------------
# Model initialization
# ---------------------------------------------------------------------------


def get_model():
    """Initialize the chat model using Ollama."""
    model_name = os.getenv("OLLAMA_MODEL", "llama3.1")
    return init_chat_model(model_name=model_name, provider="ollama", temperature=0)


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


def plan(state: PlanExecuteState) -> dict:
    """Generate a list of steps from the user query."""
    model = get_model()
    prompt = (
        "Break the following task into a concise list of steps. "
        "Return only a JSON array of strings, no other text.\n\n"
        f"Task: {state['query']}"
    )
    response = model.invoke(prompt)
    content = response.content.strip()

    # Extract the JSON array from the response.
    try:
        steps = json.loads(content)
    except json.JSONDecodeError:
        # Fallback: split by lines if JSON parsing fails.
        steps = [line.strip() for line in content.splitlines() if line.strip()]

    if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
        steps = ["Provide a final answer to the task."]

    return {"steps": steps, "current_step": 0, "responses": []}


def execute(state: PlanExecuteState) -> dict:
    """Execute the current step using the language model."""
    model = get_model()
    step = state["steps"][state["current_step"]]
    prompt = f"Perform the following step:\n{step}"
    response = model.invoke(prompt)
    responses = state["responses"] + [response.content.strip()]
    return {"responses": responses, "current_step": state["current_step"] + 1}


def router(state: PlanExecuteState) -> str:
    """Determine whether to continue executing or finalize."""
    if state["current_step"] < len(state["steps"]):
        return "continue"
    return "done"


def finalize(state: PlanExecuteState) -> dict:
    """Combine all step responses into a final answer."""
    combined = "\n\n".join(state["responses"])
    final_answer = (
        f"Task: {state['query']}\n\n"
        f"Steps completed: {len(state['responses'])}\n\n"
        f"Results:\n{combined}"
    )
    return {"final_answer": final_answer}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile the plan-and-execute graph."""
    workflow = StateGraph(PlanExecuteState)

    workflow.add_node("plan", plan)
    workflow.add_node("execute", execute)
    workflow.add_node("finalize", finalize)

    workflow.set_entry_point("plan")
    workflow.add_edge("plan", "execute")
    workflow.add_conditional_edges(
        "execute",
        router,
        {"continue": "execute", "done": "finalize"},
    )
    workflow.add_edge("finalize", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------


def main():
    """Run a sample query through the plan-and-execute workflow."""
    app = build_graph()

    query = (
        "List the first five prime numbers, then calculate their sum. "
        "Finally, explain why the sum is composite."
    )

    result = app.invoke({"query": query})
    print(result["final_answer"])


if __name__ == "__main__":
    main()
