"""Async LangGraph Agent with Structured Output using Ollama.

| Field       | Value                                      |
|-------------|--------------------------------------------|
| Model       | llama3.1 (Ollama)                          |
| Provider    | ollama                                     |
| Tools       | get_weather (async)                        |
| Output      | FinalResponse (Pydantic structured output) |

This example builds a LangGraph agent that runs asynchronously, uses a
mock weather tool, and produces a structured final response via
`with_structured_output`.
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field


class FinalResponse(BaseModel):
    """Structured output for the agent's final answer."""

    answer: str = Field(description="The final answer to the user's question")
    confidence: float = Field(description="Confidence score between 0 and 1")


@tool
async def get_weather(city: str) -> str:
    """Return the current weather for a given city."""
    weather = {
        "New York": "sunny, 25C",
        "London": "rainy, 15C",
        "Tokyo": "cloudy, 20C",
    }
    return weather.get(city, f"no weather data for {city}")


class AgentState(MessagesState):
    """State for the agent graph, including the structured final response."""

    final_response: FinalResponse


def create_agent():
    """Create and compile the async LangGraph agent."""
    tools = [get_weather]
    tool_node = ToolNode(tools)

    llm = init_chat_model(
        model=os.getenv("OLLAMA_MODEL", "llama3.1"),
        provider=os.getenv("CHAT_MODEL_PROVIDER", "ollama"),
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(tools)
    structured_llm = llm.with_structured_output(FinalResponse)

    async def call_model(state: AgentState) -> dict:
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    async def final_step(state: AgentState) -> dict:
        response = await structured_llm.ainvoke(state["messages"])
        return {"final_response": response}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return "final"

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.add_node("final", final_step)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "final": "final"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("final", END)

    return graph.compile()


async def main() -> None:
    """Run a sample question through the agent."""
    agent = create_agent()
    result = await agent.ainvoke(
        {
            "messages": [
                {"role": "user", "content": "What is the weather in New York?"}
            ]
        }
    )
    final = result["final_response"]
    print(f"Answer: {final.answer}")
    print(f"Confidence: {final.confidence}")


if __name__ == "__main__":
    asyncio.run(main())
