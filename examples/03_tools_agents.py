"""Example of using tools and agents with LangChain.

Tools are registered with the agent by passing them to create_react_agent
along with the prompt. The prompt includes the tool names, descriptions, and
argument schemas, which the model uses to decide when and how to call a tool.
The AgentExecutor then executes the selected tool and returns the observation
to the model.

The create_agent helper builds a ReAct agent from a language model and a list
of tools. Each tool's name, description, and args_schema are used to generate
the tool descriptions and input schemas shown to the model. The tools list
passed to create_react_agent is the registration mechanism; the same list is
later used by the AgentExecutor to actually run the selected tools.

Custom tools can validate their inputs and raise ToolException to provide
clear, actionable errors to the agent. The WeatherTool and CalculatorTool in
this module demonstrate this pattern: they validate user input before
performing work and raise ToolException for invalid cities, malformed
expressions, division by zero, or unexpected failures. The AgentExecutor is
configured with handle_parsing_errors=True so these exceptions are surfaced
gracefully to the model, which can then adjust its next action.
"""

import ast
import json
import re
from typing import List, Optional, Type

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain.prompts import PromptTemplate
from langchain.tools import BaseTool
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------
# Weather Tool with validation
# ---------------------------------------------------------------------

VALID_CITIES = ["san francisco", "new york", "london", "tokyo", "paris"]


def validate_city(city: str) -> str:
    """Normalize and validate a city name.

    Args:
        city: The city name to validate.

    Returns:
        The normalized city name if valid.

    Raises:
        ToolException: If the city is not in the list of valid cities.
    """
    normalized = city.strip().lower()
    if normalized not in VALID_CITIES:
        raise ToolException(
            f"Invalid city '{city}'. Valid cities are: {', '.join(VALID_CITIES)}. "
            "Please try again with a valid city."
        )
    return normalized


class WeatherInput(BaseModel):
    city: str = Field(description="The city to get weather for, e.g., 'San Francisco'.")


class WeatherTool(BaseTool):
    """Tool that returns a mock weather report for a given city."""

    name: str = "weather"
    description: str = (
        "Get the current weather for a specified city. "
        "Input should be a city name. Valid cities are: "
        + ", ".join(VALID_CITIES)
        + "."
    )
    args_schema: Type[BaseModel] = WeatherInput

    def _run(self, city: str) -> str:
        """Run the tool with the provided city."""
        try:
            normalized_city = validate_city(city)

            # Mock weather data
            weather_data = {
                "san francisco": {"temp": 15, "condition": "foggy"},
                "new york": {"temp": 22, "condition": "sunny"},
                "london": {"temp": 12, "condition": "rainy"},
                "tokyo": {"temp": 18, "condition": "cloudy"},
                "paris": {"temp": 20, "condition": "clear"},
            }
            data = weather_data[normalized_city]
            return json.dumps(
                {
                    "city": normalized_city.title(),
                    "temperature_celsius": data["temp"],
                    "condition": data["condition"],
                }
            )
        except ToolException:
            # Already a clear tool error, let it propagate to the agent
            raise
        except Exception as e:
            # Unexpected failure, provide a clear, actionable message
            raise ToolException(
                f"Unexpected error while fetching weather for '{city}': {e}"
            )

    async def _arun(self, city: str) -> str:
        """Async version of _run."""
        try:
            raise NotImplementedError("Async execution is not supported for this tool.")
        except Exception as e:
            raise ToolException(f"Async execution error: {e}")


# ---------------------------------------------------------------------
# Calculator Tool with validation
# ---------------------------------------------------------------------


def validate_expression(expression: str) -> str:
    """Validate a calculator expression.

    Args:
        expression: The expression to validate.

    Returns:
        The stripped expression if valid.

    Raises:
        ToolException: If the expression is empty, contains invalid characters,
            has invalid syntax, or uses unsupported operations.
    """
    stripped = expression.strip()
    if not stripped:
        raise ToolException("Expression cannot be empty.")
    if not re.fullmatch(r"[\d+\-*/().\s]+", stripped):
        raise ToolException(
            "Expression contains invalid characters. "
            "Only digits, +, -, *, /, parentheses, and spaces are allowed."
        )
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as e:
        raise ToolException(f"Invalid expression syntax: {e}")

    allowed_node_types = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_node_types):
            raise ToolException(
                "Expression contains unsupported operations. "
                "Only +, -, *, /, parentheses, and decimal numbers are allowed."
            )
    return stripped


class CalculatorInput(BaseModel):
    expression: str = Field(
        description="A basic arithmetic expression, e.g., '2 + 3 * 4'."
    )


class CalculatorTool(BaseTool):
    """Tool that evaluates a basic arithmetic expression."""

    name: str = "calculator"
    description: str = (
        "Evaluate a basic arithmetic expression. "
        "Supports +, -, *, /, parentheses, and decimal numbers."
    )
    args_schema: Type[BaseModel] = CalculatorInput

    def _run(self, expression: str) -> str:
        """Run the tool with the provided expression."""
        try:
            validated = validate_expression(expression)
            result = eval(validated, {"__builtins__": {}}, {})
            return json.dumps({"expression": validated, "result": result})
        except ToolException:
            raise
        except ZeroDivisionError:
            raise ToolException("Division by zero is not allowed.")
        except Exception as e:
            raise ToolException(f"Failed to evaluate expression '{expression}': {e}")

    async def _arun(self, expression: str) -> str:
        """Async version of _run."""
        try:
            raise NotImplementedError("Async execution is not supported for this tool.")
        except Exception as e:
            raise ToolException(f"Async execution error: {e}")


# ---------------------------------------------------------------------
# Agent setup
# ---------------------------------------------------------------------


def create_agent(llm, tools):
    """Create a ReAct agent with the given LLM and tools.

    The tools list registers each tool with the agent. For every tool,
    LangChain uses its `name`, `description`, and `args_schema` to build
    the tool descriptions and input schemas that are inserted into the
    prompt. The prompt template below contains `{tools}` and `{tool_names}`
    placeholders, which are automatically populated by `create_react_agent`
    from the registered tools.

    Args:
        llm: The language model to bind the tools to.
        tools: A list of tool instances to register with the agent.

    Returns:
        A ReAct agent ready to be wrapped in an AgentExecutor.
    """
    prompt = PromptTemplate.from_template(
        """You are a helpful assistant. Use the tools to answer questions.

        You have access to the following tools:
        {tools}

        Use the following format:

        Question: the input question you must answer
        Thought: you should always think about what to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer to the original input question

        Begin!

        Question: {input}
        Thought:{agent_scratchpad}"""
    )

    return create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt,
        output_parser=ReActSingleInputOutputParser(),
    )


def build_agent(
    llm: Optional[object] = None,
    tools: Optional[List[BaseTool]] = None,
) -> AgentExecutor:
    """Build an AgentExecutor with a ReAct agent and the given tools.

    Args:
        llm: The language model to use. Defaults to ChatOpenAI(model="gpt-4", temperature=0).
        tools: A list of tools for the agent. Defaults to [WeatherTool(), CalculatorTool()].

    Returns:
        An AgentExecutor configured with the agent and tools.
    """
    if llm is None:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model="gpt-4", temperature=0)

    if tools is None:
        tools = [WeatherTool(), CalculatorTool()]

    agent = create_agent(llm, tools)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
    )
    return agent_executor


if __name__ == "__main__":
    agent_executor = build_agent()
    result = agent_executor.invoke(
        {"input": "What's the weather in San Francisco?"}
    )
    print(result["output"])

    result = agent_executor.invoke(
        {"input": "What is 2 + 3 * 4?"}
    )
    print(result["output"])
