"""Example demonstrating memory in LangChain.

This module shows how to use different memory types in LangChain
conversations. It includes a helper function to create memory objects
and a function to run a simple conversation with a given memory type.
"""

from typing import Any, Optional

from langchain.chains import ConversationChain
from langchain.llms import OpenAI
from langchain.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
)


def create_memory(
    memory_type: str = "buffer",
    **kwargs: Any,
) -> Any:
    """Create a conversation memory instance.

    This helper function centralizes memory creation, making it easy to
    switch between different memory types without repeating setup code.

    Args:
        memory_type: The type of memory to create. Supported types are:
            - "buffer": ConversationBufferMemory
            - "summary": ConversationSummaryMemory
            - "window": ConversationBufferWindowMemory
        **kwargs: Additional keyword arguments passed to the memory
            constructor. For example, `k` for window memory or
            `return_messages` for buffer memory.

    Returns:
        A memory object configured according to the specified type.

    Raises:
        ValueError: If an unknown memory type is provided.
    """
    if memory_type == "buffer":
        return ConversationBufferMemory(**kwargs)
    elif memory_type == "summary":
        # Summary memory requires an LLM to generate summaries.
        llm = kwargs.pop("llm", OpenAI(temperature=0))
        return ConversationSummaryMemory(llm=llm, **kwargs)
    elif memory_type == "window":
        return ConversationBufferWindowMemory(**kwargs)
    else:
        raise ValueError(f"Unknown memory type: {memory_type}")


def run_conversation(memory: Any) -> None:
    """Run a simple two-turn conversation using the given memory.

    This function simulates a user interacting with a LangChain
    conversation chain. The memory is used to store and retrieve
    conversation history.

    Args:
        memory: A memory object created by `create_memory`.
    """
    llm = OpenAI(temperature=0)
    conversation = ConversationChain(llm=llm, memory=memory)

    print("Human: Hi, I'm Alice.")
    response = conversation.predict(input="Hi, I'm Alice.")
    print(f"AI: {response}")

    print("Human: What's my name?")
    response = conversation.predict(input="What's my name?")
    print(f"AI: {response}")


def main() -> None:
    """Demonstrate different memory types.

    This function creates and runs conversations with buffer, summary,
    and window memory types, showing how each handles conversation
    history differently.
    """
    print("=== Conversation Buffer Memory ===")
    buffer_memory = create_memory("buffer")
    run_conversation(buffer_memory)

    print("\n=== Conversation Summary Memory ===")
    summary_memory = create_memory("summary")
    run_conversation(summary_memory)

    print("\n=== Conversation Buffer Window Memory (k=2) ===")
    window_memory = create_memory("window", k=2)
    run_conversation(window_memory)


if __name__ == "__main__":
    main()
