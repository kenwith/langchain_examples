"""Tests for tools and agents."""

import pytest

from langchain_examples.tools import calculator_tool
from langchain_examples.agents import create_agent


def test_calculator_tool_sample_inputs():
    """Test calculator tool returns correct result for sample inputs."""
    assert float(calculator_tool("1 + 1")) == 2.0
    assert float(calculator_tool("2 * 3")) == 6.0
    assert float(calculator_tool("10 / 4")) == 2.5


def test_agent_creation():
    """Test agent can be created."""
    agent = create_agent()
    assert agent is not None


def test_calculator_tool_registered_and_invoked():
    """Test calculator tool is registered with the agent and invoked correctly."""
    agent = create_agent()
    assert any(tool.name == calculator_tool.name for tool in agent.tools)

    result = agent.invoke({"input": "What is 2 + 2?"})
    output = result["output"] if isinstance(result, dict) else result
    assert "4" in output
