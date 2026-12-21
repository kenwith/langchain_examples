"""Example demonstrating memory in LangChain.

This module shows how to use different memory types in LangChain
conversations. It includes helper functions to create memory objects
and trim conversation history, along with functions to run
conversations with a given memory type.

The ``run_conversation`` function runs a short two-turn exchange,
while ``run_memory_conversation`` exercises memory across multiple
turns by asking the model to recall information provided earlier in
the conversation. These helpers make it easy to compare how different
memory types retain and use conversation history.

Memory in LangChain is held in-memory for the lifetime of the
conversation object. It is not automatically persisted to disk or a
database; applications that need durable memory must save and restore
the conversation history themselves.
"""

from typing import Any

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


def trim_conversation_history(memory: Any, max_messages: int = 10) -> None:
    """Trim the raw message history stored in a memory object.

    This helper removes the oldest messages from the memory's chat
    history, keeping only the most recent ``max_messages`` messages.
    It is useful for bounding the context window when a conversation
    grows long and the memory type does not already enforce a limit.

    Note that this trims the raw message list only. For summary-based
    memory, the generated summary is not recomputed or cleared.

    Args:
        memory: A memory object created by ``create_memory``.
        max_messages: Maximum number of messages to retain. Must be
            greater than zero.

    Raises:
        ValueError: If the memory object does not expose a chat history
            or if ``max_messages`` is not positive.
    """
    if max_messages <= 0:
        raise ValueError("max_messages must be greater than zero.")

    chat_memory = getattr(memory, "chat_memory", None)
    if chat_memory is None or not hasattr(chat_memory, "messages"):
        raise ValueError("Memory type does not support trimming.")

    messages = chat_memory.messages
    if len(messages) > max_messages:
        chat_memory.messages = messages[-max_messages:]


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


def run_memory_conversation(memory: Any) -> None:
    """Run a multi-turn conversation using the given memory.

    This function simulates a longer user interaction with a LangChain
    conversation chain. It provides several turns that require the model
    to remember facts introduced earlier in the conversation, which
    exercises the memory object's ability to retain and retrieve
    context across multiple exchanges.

    Args:
        memory: A memory object created by `create_memory`.
    """
    llm = OpenAI(temperature=0)
    conversation = ConversationChain(llm=llm, memory=memory)

    print("Human: Hi, I'm Alice and I work as a software engineer.")
    response = conversation.predict(input="Hi, I'm Alice and I work as a software engineer.")
    print(f"AI: {response}")

    print("Human: What do I do for a living?")
    response = conversation.predict(input="What do I do for a living?")
    print(f"AI: {response}")

    print("Human: I also enjoy hiking on weekends.")
    response = conversation.predict(input="I also enjoy hiking on weekends.")
    print(f"AI: {response}")

    print("Human: What are my hobbies?")
    response = conversation.predict(input="What are my hobbies?")
    print(f"AI: {response}")

    print("Human: What is my name and profession?")
    response = conversation.predict(input="What is my name and profession?")
    print(f"AI: {response}")


def main() -> None:
    """Demonstrate different memory types, trimming, and multi-turn memory.

    This function creates and runs conversations with buffer, summary,
    and window memory types, showing how each handles conversation
    history differently. It also demonstrates trimming a buffer memory
    after a conversation has been recorded, and runs a multi-turn
    conversation to exercise memory across several exchanges.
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

    print("\n=== Multi-Turn Memory Exercise ===")
    multi_turn_memory = create_memory("buffer")
    run_memory_conversation(multi_turn_memory)

    print("\n=== Trimming Conversation History ===")
    trim_conversation_history(buffer_memory, max_messages=2)
    print("Trimmed buffer memory to the last 2 messages.")


if __name__ == "__main__":
    main()
