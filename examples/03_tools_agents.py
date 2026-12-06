"""Example of using tools and agents with LangChain.

Tools are bound to the model by passing them to create_react_agent along
with the prompt. The prompt includes the tool names, descriptions, and
argument schemas, which the model uses to decide when and how to call a
tool. The AgentExecutor then executes the selected tool and returns the
observation to the model.
"""

import json
from typing import Optional, Type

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
# Agent setup
# ---------------------------------------------------------------------

def create_agent(llm, tools):
    """Create a ReAct agent with the given LLM and tools."""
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


def build_agent() -> AgentExecutor:
    """Build an AgentExecutor with a ReAct agent and the weather tool."""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4", temperature=0)

    tools = [WeatherTool()]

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
