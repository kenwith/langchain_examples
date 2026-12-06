"""
Example 114: Concurrent Batch Inference

This example demonstrates two approaches for running concurrent inference
with a provider-agnostic chat model:

+-------------------+------------------------------------------------------+
| Approach          | Description                                          |
+===================+======================================================+
| `abatch`          | Processes a list of message batches concurrently.   |
+-------------------+------------------------------------------------------+
| `asyncio.gather`  | Runs multiple `ainvoke` calls concurrently.         |
+-------------------+------------------------------------------------------+

The model is initialized with `init_chat_model`, which supports multiple
providers via environment variables.
"""

import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage


def get_model():
    """Initialize and return a provider-agnostic chat model."""
    return init_chat_model(
        model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        model_provider=os.getenv("CHAT_MODEL_PROVIDER", "openai"),
        api_key=os.getenv("CHAT_MODEL_API_KEY"),
    )


async def run_abatch_demo():
    """Run concurrent inference using abatch."""
    model = get_model()
    messages = [
        [HumanMessage(content="What is the capital of France?")],
        [HumanMessage(content="What is the capital of Japan?")],
        [HumanMessage(content="What is the capital of Brazil?")],
    ]
    responses = await model.abatch(messages)
    for question, response in zip(messages, responses):
        print(f"Q: {question[0].content}")
        print(f"A: {response.content}\n")


async def run_asyncio_gather_demo():
    """Run concurrent inference using asyncio.gather."""
    model = get_model()
    prompts = [
        "Explain quantum computing in one sentence.",
        "Explain machine learning in one sentence.",
        "Explain blockchain in one sentence.",
    ]
    tasks = [model.ainvoke([HumanMessage(content=prompt)]) for prompt in prompts]
    responses = await asyncio.gather(*tasks)
    for prompt, response in zip(prompts, responses):
        print(f"Q: {prompt}")
        print(f"A: {response.content}\n")


async def main():
    """Run both demos sequentially."""
    print("=== Batch Inference with abatch ===")
    await run_abatch_demo()
    print("\n=== Batch Inference with asyncio.gather ===")
    await run_asyncio_gather_demo()


if __name__ == "__main__":
    asyncio.run(main())
