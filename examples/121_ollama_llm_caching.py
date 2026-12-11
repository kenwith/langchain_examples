"""Example 121: Ollama LLM Caching.

Demonstrates caching repeated Ollama model calls with InMemoryCache and
init_chat_model.
"""

from langchain.chat_models import init_chat_model
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

MODEL_NAME = "llama3.2"
MODEL_PROVIDER = "ollama"
PROMPT = "What is the capital of France?"


def create_model():
    """Create a chat model using init_chat_model."""
    return init_chat_model(MODEL_NAME, model_provider=MODEL_PROVIDER)


def run_cached_inference(model, prompt):
    """Run two identical prompts to demonstrate InMemoryCache."""
    set_llm_cache(InMemoryCache())

    first_response = model.invoke(prompt)
    print("First response:", first_response.content)

    second_response = model.invoke(prompt)
    print("Second response:", second_response.content)

    print("The second call was served from the in-memory cache.")


def main():
    """Run the example."""
    model = create_model()
    run_cached_inference(model, PROMPT)


if __name__ == "__main__":
    main()
