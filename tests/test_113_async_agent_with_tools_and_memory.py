"""Tests for the async agent with tools and memory example.

Test Matrix
-----------

| Scenario | Tool Mock | Expected Outcome |
|----------|-----------|------------------|
| Async agent with tool and memory | `get_current_time` returns `"12:00 PM"` | Output contains `"12:00 PM"` and memory stores the exchange |
"""

import asyncio
import os
from unittest.mock import AsyncMock, patch

from langchain.agents import AgentExecutor, create_react_agent
from langchain.chat_models import init_chat_model
from langchain.memory import ConversationBufferMemory
from langchain_core.language_models.fake_chat_models import FakeMessagesListModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool


def _build_executor(model, tools, memory):
    """Build an AgentExecutor with a ReAct agent and conversation memory."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant."),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )
    agent = create_react_agent(model, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=False)


def test_async_agent_with_tools_and_memory():
    """Verify that the agent integrates tool responses and memory."""
