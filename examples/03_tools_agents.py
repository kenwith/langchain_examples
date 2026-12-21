"""
This module demonstrates how to create and run an agent using LangChain.
It includes helper functions for constructing the underlying agent
(build_tool_agent), wrapping it in an executor (create_agent), and for
running queries (run_agent), all with type hints and clear documentation.
The agent is configured with a set of tools (search, calculator, and capital
lookup) and uses a ReAct-style prompt to reason and act. The example shows how
to set up the agent, run it with a query, and handle the response.
It also validates that required provider credentials are present before
execution, and wraps tool execution to provide clear error messages.
"""

import ast
import operator
import os
from typing import Any, Dict, List, Optional

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.tools import Tool
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.tools import tool

# Supported arithmetic operators for the calculator tool.
_OPERATORS: Dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_expression(node: ast.AST) -> float:
    """Recursively evaluate an arithmetic expression represented as an AST.

    This helper function safely evaluates arithmetic expressions without
    using Python's built-in eval, reducing the risk of arbitrary code
    execution. It supports binary and unary operations defined in the
    _OPERATORS dictionary.

    Args:
        node: The AST node to evaluate.

    Returns:
        The numeric result of the expression.

    Raises:
        ValueError: If the node contains an unsupported operation or constant.
    """
    if isinstance(node, ast.Expression):
        return _eval_expression(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value}")

    if isinstance(node, ast.BinOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_eval_expression(node.left), _eval_expression(node.right))

    if isinstance(node, ast.UnaryOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_expression(node.operand))

    raise ValueError(f"Unsupported expression: {type(node).__name__}")


@tool("search")
def search_tool(query: str) -> str:
    """Search the web for current information.

    This tool is a placeholder for a real web search API. It returns
    a simulated result that includes the original query. In a production
    environment, this function would call a search engine and return
    relevant snippets or links.

    Args:
        query: The search query string, e.g., "current weather in London".

    Returns:
        A string containing the simulated search results.
    """
    # In a real implementation, this would call a search API and process
    # the response. The placeholder simply echoes the query to demonstrate
    # the tool interface expected by the agent.
    return f"Search results for: {query}"


@tool("Calculator")
def custom_calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Supports arithmetic operations including addition, subtraction,
    multiplication, division, and percentages. The input should be a
    mathematical expression as a string, for example:
    - "15% of 80"
    - "3 * 4"
    - "(2 + 3) * 5"

    The implementation uses a safe AST-based evaluator instead of the
    built-in eval, and also handles percentage expressions in the
    "X% of Y" format.

    Args:
        expression: The mathematical expression to evaluate.

    Returns:
        The calculated result as a string.

    Raises:
        TypeError: If the expression is not a string.
        ValueError: If the expression is empty, contains only whitespace,
            or is not a valid arithmetic expression.

    Registration:
        This tool is registered with the agent via the @tool decorator.
        It is included in the list of tools returned by create_tools(),
        which is then passed to the agent executor. The registration
        process allows the agent to recognize and invoke this tool by
        its name, "Calculator", during its reasoning loop.
    """
    # Validate input before passing to the calculator.
    if not isinstance(expression, str):
        raise TypeError("Expression must be a string.")
    if not expression.strip():
        raise ValueError("Expression cannot be empty or whitespace.")

    # Handle percentage expressions like "15% of 80".
    if "% of" in expression:
        try:
            percent_str, number_str = expression.split("% of", 1)
            percent = float(percent_str.strip())
            number = float(number_str.strip())
            result = (percent / 100.0) * number
            return str(result)
        except ValueError:
            raise ValueError(
                "Invalid percentage expression. Expected format: '15% of 80'"
            )

    # Parse and evaluate the arithmetic expression safely.
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_expression(tree)
    except SyntaxError:
        raise ValueError("Invalid arithmetic expression.")
    except ZeroDivisionError:
        raise ValueError("Division by zero is not allowed.")

    return str(result)


@tool("capital_lookup")
def capital_lookup(country: str) -> str:
    """Look up the capital city of a given country.

    This tool provides a simple static mapping from country names to their
    capital cities. It is intended to demonstrate how an agent can call a
    tool with a specific input and receive a structured output. In a real
    application, this could be replaced with a database or API call.

    Args:
        country: The name of the country, e.g., "France".

    Returns:
        A string with the capital city, or an error message if the country
        is not found.

    Registration:
        This tool is registered with the agent via the @tool decorator.
        It is included in the list of tools returned by create_tools(),
        which is then passed to the agent executor. The agent can invoke
        this tool by its name, "capital_lookup", during its reasoning loop.
    """
    capitals = {
        "france": "Paris",
        "germany": "Berlin",
        "italy": "Rome",
        "spain": "Madrid",
        "usa": "Washington, D.C.",
        "united states": "Washington, D.C.",
        "united kingdom": "London",
        "uk": "London",
    }
    return capitals.get(country.lower(), f"Capital not found for {country}.")


def create_tools() -> List[Tool]:
    """Create and return a list of tools for the agent."""
    tools = [
        custom_calculator,
        search_tool,
        capital_lookup,
    ]
    return tools


def build_tool_agent(model: str = "text-davinci-003") -> Any:
    """Build and return a configured ReAct agent.

    This helper creates the language model, tools, and prompt template,
    then constructs a ReAct agent. It is used by create_agent to obtain
    the agent before wrapping it in an AgentExecutor. The agent is
    configured with the default tools from create_tools().

    Before creating the language model, the function checks that the
    required provider credentials are available. If the OPENAI_API_KEY
    environment variable is not set, a ValueError is raised with a clear
    message.

    Args:
        model: The OpenAI model to use (default: "text-davinci-003").

    Returns:
        A configured ReAct agent instance.

    Raises:
        ValueError: If the OPENAI_API_KEY environment variable is not set.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "Missing OpenAI API key. Set the OPENAI_API_KEY environment variable "
            "to use this agent."
        )

    llm = OpenAI(model=model, temperature=0)
    tools = create_tools()
    prompt = PromptTemplate.from_template(
        "Answer the following question as best you can. "
        "You have access to the following tools:\n\n{tools}\n\n"
        "Use the following format:\n"
        "Question: the input question you must answer\n"
        "Thought: you should always think about what to do\n"
        "Action: the action to take, should be one of [{tool_names}]\n"
        "Action Input: the input to the action\n"
        "Observation: the result of the action\n"
        "... (this Thought/Action/Action Input/Observation can repeat N times)\n"
        "Thought: I now know the final answer\n"
        "Final Answer: the final answer to the original input question\n\n"
        "Question: {input}\n"
        "Thought:"
    )
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    return agent


def create_agent(model: str = "text-davinci-003") -> AgentExecutor:
    """Create and return an agent executor with the given model and default tools.

    This function uses build_tool_agent to construct the underlying ReAct
    agent, then wraps it in an AgentExecutor. The executor handles the
    interaction loop and error recovery.

    Args:
        model: The OpenAI model to use (default: "text-davinci-003").

    Returns:
        An AgentExecutor instance ready to process queries.

    Raises:
        ValueError: If the OPENAI_API_KEY environment variable is not set.
    """
    agent = build_tool_agent(model=model)
    tools = create_tools()
    agent_executor = AgentExecutor.from_agent_and_tools(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )
    return agent_executor


def run_agent(query: str, model: Optional[str] = "text-davinci-003") -> str:
    """
    Run an agent with the given query, wrapping tool execution and providing
    clear error messages for missing provider credentials.

    This convenience wrapper creates a fresh agent executor for each call.
    It relies on create_agent to validate credentials and set up the executor.
    The agent invocation is wrapped in a try/except block so that any errors
    during tool execution are re-raised with additional context.

    For multiple queries, consider creating the agent once and reusing it to
    avoid repeated setup overhead.

    Args:
        query: The user query to process.
        model: The OpenAI model to use (default: "text-davinci-003").

    Returns:
        The agent's response as a string.

    Raises:
        ValueError: If the required provider credentials are missing.
        RuntimeError: If the agent execution fails for any other reason.
    """
    # Agent construction is delegated to the create_agent helper.
    agent_executor = create_agent(model=model)
    try:
        response = agent_executor.invoke({"input": query})
    except Exception as exc:
        raise RuntimeError(f"Agent execution failed: {exc}") from exc
    return response["output"]


def main() -> None:
    """Demonstrate the agent with a few example queries.

    The queries are chosen to trigger different tools:
    - The first query uses the calculator tool for a percentage calculation.
    - The second query uses the search tool to fetch current information.
    - The third query uses the calculator tool for a square root (via exponentiation).
    - The fourth query uses the capital_lookup tool to retrieve a country's capital.
    """
    queries = [
        "What is 15% of 80?",
        "Who is the president of the United States?",
        "What is the square root of 144?",
        "What is the capital of France?",
    ]
    for query in queries:
        print(f"Query: {query}")
        result = run_agent(query)
        print(f"Result: {result}\n")


if __name__ == "__main__":
    main()
