"""
# 124. Async Ollama Agent with Structured Output

| | |
|---|---|
| Description | Demonstrates an asynchronous Ollama agent that returns schema-validated structured output. |
| Model | llama3.1 (configurable via OLLAMA_MODEL) |
| Environment | Ollama server at OLLAMA_BASE_URL (default http://localhost:11434) |
| Dependencies | langchain, langchain-ollama, pydantic |
"""

import asyncio
import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field


class Movie(BaseModel):
    """Schema for a movie review extraction."""

    title: str = Field(description="The movie title")
    director: str = Field(description="The director's full name")
    year: int = Field(description="Release year")
    rating: float = Field(description="Rating out of 10")


async def main() -> None:
    """Run an asynchronous Ollama agent with structured output."""
    model = init_chat_model(
        os.getenv("OLLAMA_MODEL", "llama3.1"),
        model_provider="ollama",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
    )

    agent = create_agent(
        model,
        tools=[],
        response_format=Movie,
    )

    query = (
        "Extract the movie details from: "
        "'Inception, directed by Christopher Nolan, came out in 2010 "
        "and has a rating of 8.8.'"
    )

    result = await agent.ainvoke({"input": query})
    print(result["output"])


if __name__ == "__main__":
    asyncio.run(main())
