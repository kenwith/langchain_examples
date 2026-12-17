"""Example 133: Ollama Async Batch Inference

| Field       | Value                                                      |
|-------------|------------------------------------------------------------|
| Example     | 133                                                        |
| Title       | Ollama Async Batch Inference                               |
| Description | Run batch inference asynchronously with Ollama and LangChain. |
| Model       | llama3.1 (or OLLAMA_MODEL env var)                         |
| Provider    | Ollama                                                     |

This example creates a chat model using LangChain's provider-agnostic
``init_chat_model`` function and sends multiple prompts concurrently with
``asyncio.gather``. Responses are returned in the same order as the input
prompts.
"""

import asyncio
import os

from langchain.chat_models import init_chat_model


async def generate_response(model, prompt: str) -> str:
    """Generate a single response from the given prompt."""
    response = await model.ainvoke(prompt)
    return response.content


async def run_batch(
    prompts: list[str],
    model_name: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
) -> list[str]:
    """Run async batch inference with Ollama.

    Args:
        prompts: List of prompts to send to the model.
        model_name: Ollama model name. Defaults to ``OLLAMA_MODEL`` env var.
        base_url: Ollama base URL. Defaults to ``OLLAMA_BASE_URL`` env var.
        temperature: Sampling temperature.

    Returns:
        List of model responses in the same order as ``prompts``.
    """
    model = init_chat_model(
        model_name or os.getenv("OLLAMA_MODEL", "llama3.1"),
        model_provider="ollama",
        base_url=base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=temperature,
    )

    responses = await asyncio.gather(
        *(generate_response(model, prompt) for prompt in prompts)
    )
    return responses


async def main() -> None:
    """Run a small demo batch."""
    prompts = [
        "Explain async programming in one sentence.",
        "Explain batch inference in one sentence.",
        "Explain LangChain in one sentence.",
    ]

    responses = await run_batch(prompts)

    for prompt, response in zip(prompts, responses):
        print(f"Prompt: {prompt}")
        print(f"Response: {response}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
