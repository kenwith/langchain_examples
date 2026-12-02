"""Example 106: Ollama Async LangGraph Parallel Execution

Runs multiple LangGraph nodes concurrently using Ollama and async execution.
This example builds a simple graph that generates a topic, then writes a story
and a poem in parallel, and finally combines them into a single response.

The build_graph() helper returns a compiled graph that can be imported and
used by tests, allowing the async parallel workflow to be reused outside of
the script entry point.
"""

import asyncio
import os
from typing import TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

__all__ = ["State", "build_graph"]

# Provider-agnostic model initialization.
# Set MODEL to e.g. "ollama/llama3.2" or "openai/gpt-4o-mini".
# For Ollama, OLLAMA_BASE_URL can be used to point to a custom server.
model = os.getenv("MODEL", "ollama/llama3.2")
model_kwargs = {"temperature": 0}
if "ollama" in model:
    model_kwargs["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
llm = init_chat_model(model, **model_kwargs)


class State(TypedDict):
    topic: str
    story: str
    poem: str
    combined: str


async def generate_topic(state: State) -> dict:
    """Generate a creative topic using the language model."""
    print("Generating topic...")
    prompt = "Propose a single creative topic for a short story and a poem. Return only the topic."
    response = await llm.ainvoke(prompt)
    return {"topic": str(response.content)}


async def write_story(state: State) -> dict:
    """Write a short story based on the topic."""
    print("Writing story...")
    prompt = f"Write a short story about: {state['topic']}"
    response = await llm.ainvoke(prompt)
    return {"story": str(response.content)}


async def write_poem(state: State) -> dict:
    """Write a poem based on the topic."""
    print("Writing poem...")
    prompt = f"Write a poem about: {state['topic']}"
    response = await llm.ainvoke(prompt)
    return {"poem": str(response.content)}


async def combine(state: State) -> dict:
    """Combine the story and poem into a single output."""
    print("Combining story and poem...")
    prompt = (
        f"Combine the following story and poem into a single cohesive piece:\n\n"
        f"Story:\n{state['story']}\n\nPoem:\n{state['poem']}"
    )
    response = await llm.ainvoke(prompt)
    return {"combined": str(response.content)}


def build_graph():
    """Build and compile the LangGraph state graph."""
    graph = StateGraph(State)
    graph.add_node("generate_topic", generate_topic)
    graph.add_node("write_story", write_story)
    graph.add_node("write_poem", write_poem)
    graph.add_node("combine", combine)

    graph.add_edge(START, "generate_topic")
    graph.add_edge("generate_topic", "write_story")
    graph.add_edge("generate_topic", "write_poem")
    graph.add_edge("write_story", "combine")
    graph.add_edge("write_poem", "combine")
    graph.add_edge("combine", END)

    return graph.compile()


async def main():
    """Run the graph asynchronously and print the combined result."""
    app = build_graph()
    result = await app.ainvoke({"topic": ""})
    print("\nCombined output:\n")
    print(result["combined"])


if __name__ == "__main__":
    asyncio.run(main())
