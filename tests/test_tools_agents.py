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
