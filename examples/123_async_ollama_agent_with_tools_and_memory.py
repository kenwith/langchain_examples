"""
Example 123: Async Ollama Agent with Tools and Memory

This example demonstrates an asynchronous LangChain agent powered by Ollama,
equipped with custom tools and conversational memory. The agent uses
provider-agnostic `init_chat_model` to initialize the chat model, making it
portable across different providers. The agent maintains a conversation buffer
memory to remember prior interactions.
"""

import asyncio
import os
from datetime import datetime
from typing import Optional, Type

from langchain.agents import AgentExecutor, create_react_agent
from langchain.chat_models import init_chat_model
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.tools import BaseTool, tool
from pydantic import BaseModel, Field

# -----------------------------------------------------------------------------
# Tool definitions
# -----------------------------------------------------------------------------

class CurrentTimeInput(BaseModel):
    """Input schema for the current time tool."""
    pass

class CurrentTimeTool(BaseTool):
    """Tool that returns the current date and time."""
    name: str = "current_time"
    description: str = "Provides the current date and time in ISO format."
    args_schema: Type[BaseModel] = CurrentTimeInput

    def _run(self) -> str:
        """Return current datetime."""
        return datetime.now().isoformat()

    async def _arun(self) -> str:
        """Async version of the run method."""
        return self._run()

@tool
def add_numbers(a: int, b: int) -> int:
    """Adds two integers and returns the result."""
    return a + b

# -----------------------------------------------------------------------------
# Agent setup
# -----------------------------------------------------------------------------

def create_agent() -> AgentExecutor:
    """
    Creates an asynchronous ReAct agent with tools and conversational memory.

    Returns:
        AgentExecutor: Configured agent executor.
    """
    # Initialize the chat model using provider-agnostic init_chat_model.
    # The model provider and name are taken from environment variables with
    # sensible defaults for a local Ollama instance.
    model_name = os.getenv("OLLAMA_MODEL", "llama3")
    model_provider = os.getenv("OLLAMA_PROVIDER", "ollama")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    llm = init_chat_model(
        model_name,
        model_provider=model_provider,
        base_url=base_url,
        temperature=0.1,
    )

    # Define the tools the agent can use.
    tools = [CurrentTimeTool(), add_numbers]

    # Set up conversational memory to remember previous interactions.
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        max_token_limit=2000,
    )

    # Prompt template for the ReAct agent.
    prompt = PromptTemplate.from_template(
        """
        You are a helpful and knowledgeable assistant. Use the available tools
        when necessary to provide accurate answers.

        Conversation history:
        {chat_history}

        User query: {input}

        Thought: {agent_scratchpad}
        """
    )

    # Build the ReAct agent.
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    # Return an asynchronous executor.
    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=3,
        early_stopping_method="generate",
    )

# -----------------------------------------------------------------------------
# Demo execution
# -----------------------------------------------------------------------------

async def run_demo() -> None:
    """Runs a simple conversational demo with the agent."""
    agent = create_agent()

    # First interaction
    response1 = await agent.ainvoke({"input": "What time is it?"})
    print(f"User: What time is it?\nAgent: {response1['output']}\n")

    # Second interaction (tests memory)
    response2 = await agent.ainvoke({"input": "Remember that I have a meeting at 3 PM. What time is it now?"})
    print(f"User: Remember that I have a meeting at 3 PM. What time is it now?\nAgent: {response2['output']}\n")

    # Third interaction (uses tool)
    response3 = await agent.ainvoke({"input": "Add 5 and 3."})
    print(f"User: Add 5 and 3.\nAgent: {response3['output']}\n")

if __name__ == "__main__":
    asyncio.run(run_demo())
