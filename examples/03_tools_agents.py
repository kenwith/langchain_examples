"""
This module demonstrates how to create and run an agent using LangChain.
It includes a run_agent helper function with type hints and an improved
module docstring explaining the purpose and usage.
"""

from typing import List, Optional, Any

from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.tools import Tool
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.tools import BaseTool
from langchain.tools.calculator import Calculator
from langchain.tools.search.tools import SearchTool


class CustomSearchTool(BaseTool):
    """A simple search tool placeholder."""
    name = "search"
    description = "Search the web for current information."

    def _run(self, query: str) -> str:
        # In a real implementation, you would call a search API.
        return f"Search results for: {query}"

    async def _arun(self, query: str) -> str:
        # Async version.
        return self._run(query)


def create_tools() -> List[Tool]:
    """Create and return a list of tools for the agent."""
    calculator = Calculator()
    search_tool = CustomSearchTool()
    tools = [
        Tool(
            name="Calculator",
            func=calculator.run,
            description="Useful for arithmetic operations."
        ),
        Tool(
            name="Search",
            func=search_tool.run,
            description="Useful for searching current information."
        )
    ]
    return tools


def run_agent(query: str, model: Optional[str] = "text-davinci-003") -> str:
    """
    Run an agent with the given query.

    Args:
        query: The user query to process.
        model: The OpenAI model to use (default: "text-davinci-003").

    Returns:
        The agent's response as a string.
    """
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
    agent_executor = AgentExecutor.from_agent_and_tools(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )
    response = agent_executor.invoke({"input": query})
    return response["output"]


if __name__ == "__main__":
    # Example usage
    result = run_agent("What is 15% of 80?")
    print(result)
