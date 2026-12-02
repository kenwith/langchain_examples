"""Mock-based test for the plan-and-execute graph with Ollama."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END


def build_plan_and_execute_graph(llm):
    """Build the plan-and-execute graph using the provided LLM."""
    # Define state
    class PlanExecuteState(dict):
        pass

    # Define nodes
    def plan_node(state):
        response = llm.invoke(f"Plan: {state['input']}")
        return {"plan": response.content}

    def execute_node(state):
        response = llm.invoke(f"Execute: {state['plan']}")
        return {"result": response.content}

    def should_continue(state):
        return END

    # Build graph
    graph = StateGraph(PlanExecuteState)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.set_entry_point("plan")
    graph.add_conditional_edges("plan", should_continue, {END: "execute"})
    graph.add_edge("execute", END)
    return graph.compile()


@patch("langchain_ollama.ChatOllama")
def test_plan_and_execute_graph_runs_with_mock_ollama(MockChatOllama):
    """Verify the graph builds and runs without live API calls."""
    # Configure the mock LLM
    mock_llm = MockChatOllama.return_value
    mock_response = MagicMock()
    mock_response.content = "mocked response"
    mock_llm.invoke.return_value = mock_response

    # Build the graph
    graph = build_plan_and_execute_graph(mock_llm)

    # Execute the graph
    result = graph.invoke({"input": "Test input"})

    # Verify results
    assert result["plan"] == "mocked response"
    assert result["result"] == "mocked response"
    mock_llm.invoke.assert_called()
