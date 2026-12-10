"""Example 120: Async Ollama Multi-Agent Collaboration.

| Field    | Value                                                       |
|----------|-------------------------------------------------------------|
| Provider | Ollama                                                      |
| Model    | llama3.1 (override with OLLAMA_MODEL environment variable)  |
| Purpose  | Demonstrate multiple agents collaborating asynchronously    |
"""

import asyncio
import os

from langchain.chat_models import init_chat_model


async def run_agent(role: str, task: str, model) -> str:
    """Run a single agent with a given role on the shared task."""
    system_prompt = f"You are a {role}. Provide your perspective on the task."
    messages = [
        ("system", system_prompt),
        ("human", task),
    ]
    response = await model.ainvoke(messages)
    return response.content


async def collaborate(task: str) -> str:
    """Run multiple agents concurrently and synthesize their responses."""
    model = init_chat_model(
        os.getenv("OLLAMA_MODEL", "llama3.1"),
        model_provider="ollama",
        temperature=0.7,
    )

    roles = ["researcher", "writer", "critic"]
    results = await asyncio.gather(*(run_agent(role, task, model) for role in roles))

    combined = "\n\n".join(results)
    synthesis_prompt = (
        f"Given the following contributions, produce a final answer.\n"
        f"Task: {task}\n\nContributions:\n{combined}"
    )
    final_response = await model.ainvoke(synthesis_prompt)
    return final_response.content


async def main() -> None:
    """Run the collaboration example."""
    # Requires a local Ollama server running with the specified model pulled.
    task = "Write a short blog post about the benefits of asynchronous programming."
    result = await collaborate(task)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
