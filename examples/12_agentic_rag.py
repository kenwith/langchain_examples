"""
Example: Agentic RAG

This example demonstrates an agentic retrieval-augmented generation (RAG)
workflow. A ReAct agent decides when to query a retriever tool, reads the
retrieved document chunks, and produces a final answer grounded in that
context. The agent can issue multiple retrieval actions to refine its search
before answering.

The system is composed of the following parts:

- An in-memory FAISS vector store built from a small set of sample documents
  about LangChain concepts. The vector store is created by create_vectorstore()
  and exposed as a retriever by build_retriever().
- A retriever tool (create_retriever_tool()) that wraps the retriever with a
  retry decorator. The tool accepts a natural-language query, rewrites it
  into a standalone search query using a chat model, retrieves the top-k
  matching chunks, and returns them along with their metadata (source,
  title, URL) as the observation for the agent.
- A ReAct agent (create_agent()) that uses a prompt enforcing the
  Thought/Action/Action Input/Observation loop. The agent is powered by a
  chat model configured through init_chat_model().
- An AgentExecutor (build_agent()) that runs the agent with the retriever
  tool, enables verbose logging, handles parsing errors, and keeps
  intermediate steps so that retrieved sources can be cited later.
- A post-processing step (run_agentic_rag() and format_sources()) that
  appends a "Sources:" line to the final answer using the source names
  from the tool observations.

The agentic RAG loop works as follows:

1. The user provides a question.
2. The agent (powered by an LLM) reasons about whether it needs external
   context to answer the question.
3. If context is needed, the agent emits an Action that calls the retriever
   tool with a search query.
4. The retriever tool rewrites the query to improve retrieval relevance,
   searches the FAISS vector store, and returns the most relevant document
   chunks as the Observation.
5. The agent reads the Observation and either:
   - calls the retriever tool again with a refined query, or
   - produces a Final Answer grounded in the retrieved context.

This Thought/Action/Observation cycle continues until the agent has enough
information to answer the question. The retriever tool is wrapped with a
retry decorator to handle transient failures.

After the agent finishes, the final answer is augmented with the names of the
retrieved sources so users can verify where the agent obtained its information.

Prerequisites:
- Set OPENAI_API_KEY environment variable (or another supported provider)
- Install required packages:
    pip install langchain langchain-community langchain-openai faiss-cpu

Run:
    python examples/12_agentic_rag.py
"""

import os
import time
from functools import wraps

from langchain.agents import AgentExecutor, create_react_agent
from langchain.chat_models import init_chat_model
from langchain.tools import Tool
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAIEmbeddings

# ----------
# Sample documents
# ----------

SAMPLE_DOCUMENTS = [
    Document(
        page_content="LangChain is a framework for developing applications "
        "powered by language models.",
        metadata={
            "source": "langchain_framework",
            "title": "LangChain Framework Overview",
            "url": "https://docs.langchain.com/docs/intro",
        },
    ),
    Document(
        page_content="Agents use a language model to choose a sequence of "
        "actions to take to accomplish a goal.",
        metadata={
            "source": "agents_overview",
            "title": "Agents Overview",
            "url": "https://docs.langchain.com/docs/concepts/agents",
        },
    ),
    Document(
        page_content="Retrieval-augmented generation (RAG) combines a "
        "retrieval step with a generation step to produce answers grounded "
        "in external knowledge.",
        metadata={
            "source": "rag_concept",
            "title": "Retrieval-Augmented Generation (RAG)",
            "url": "https://docs.langchain.com/docs/concepts/rag",
        },
    ),
    Document(
        page_content="A retriever tool fetches relevant document chunks from "
        "a vector store based on a natural language query.",
        metadata={
            "source": "retriever_tool",
            "title": "Retriever Tools",
            "url": "https://docs.langchain.com/docs/how_to/retriever_tools",
        },
    ),
    Document(
        page_content="The ReAct loop alternates between reasoning (Thought) "
        "and acting (Action) until a final answer is reached.",
        metadata={
            "source": "react_loop",
            "title": "ReAct Loop",
            "url": "https://docs.langchain.com/docs/concepts/react",
        },
    ),
]

# ----------
# Functions
# ----------


def retry(max_retries=3, base_delay=0.5, backoff_factor=2.0):
    """Retry a function call on transient exceptions with exponential backoff.

    Args:
        max_retries: Maximum number of attempts before giving up.
        base_delay: Initial delay between retries in seconds.
        backoff_factor: Multiplier applied to the delay after each retry.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay
            for attempt in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if attempt == max_retries:
                        raise
                    print(
                        f"Tool call failed (attempt {attempt}/{max_retries}): "
                        f"{exc}. Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    delay *= backoff_factor
            # This line is never reached, but satisfies linters that expect
            # a return statement after the loop.
            return func(*args, **kwargs)
        return wrapper
    return decorator


def create_vectorstore():
    """Create an in-memory FAISS vector store from sample documents."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(SAMPLE_DOCUMENTS, embeddings)


def build_retriever():
    """Build a retriever over the sample vector store.

    The retriever is configured to return the top 3 matching document chunks
    for a given query. It is used by the retriever tool and can also be
    tested independently.
    """
    vectorstore = create_vectorstore()
    return vectorstore.as_retriever(search_kwargs={"k": 3})


def rewrite_query(query: str, llm) -> str:
    """Rewrite a user query into a standalone search query.

    The rewritten query is more likely to retrieve relevant document chunks
    from the vector store because it focuses on key concepts and removes
    conversational phrasing.

    Args:
        query: The original query from the agent.
        llm: A chat model used for rewriting.

    Returns:
        A rewritten query string.
    """
    prompt = PromptTemplate.from_template(
        "Rewrite the following question as a concise, keyword-focused search "
        "query for a documentation retrieval system. Preserve all important "
        "terms and remove conversational filler.\n\n"
        "Original question: {query}\n\n"
        "Rewritten query:"
    )
    response = llm.invoke(prompt.format(query=query))
    # The response may be a string or an AIMessage with content
    if hasattr(response, "content"):
        return response.content.strip()
    return str(response).strip()


def create_retriever_tool(llm=None) -> Tool:
    """Create a retriever tool that searches the vector store.

    The tool is called by the agent during the ReAct loop. It optionally
    rewrites the query for retrieval relevance, embeds the query, retrieves
    the top-k matching documents from FAISS, and returns the formatted chunks
    as the observation for the agent to reason over. Each chunk includes its
    full metadata (source, title, URL) so the agent can cite it in the final
    answer.
    """
    retriever = build_retriever()

    @retry(max_retries=3, base_delay=0.5, backoff_factor=2.0)
    def search(query: str) -> str:
        if llm is not None:
            query = rewrite_query(query, llm)
        docs = retriever.invoke(query)
        if not docs:
            return (
                "No relevant documents were found in the knowledge base. "
                "Politely explain that you don't have information about this "
                "topic, and suggest trying a different question or consulting "
                "the official documentation."
            )
        formatted = []
        for doc in docs:
            metadata = doc.metadata
            source = metadata.get("source", "unknown")
            title = metadata.get("title", "N/A")
            url = metadata.get("url", "N/A")
            formatted.append(
                f"Source: {source}\nTitle: {title}\nURL: {url}\n"
                f"Content: {doc.page_content}"
            )
        return "\n\n".join(formatted)

    return Tool.from_function(
        name="search_langchain_docs",
        func=search,
        description=(
            "Search the LangChain documentation for relevant context. "
            "Use this tool when you need to answer questions about LangChain, "
            "agents, RAG, or related concepts. The result includes the source "
            "name, title, and URL for each retrieved chunk."
        ),
    )


def format_sources(intermediate_steps):
    """Render retrieved document source names as a provenance line.

    Extracts source names from the tool observations in the agent's
    intermediate steps and returns them as a comma-separated "Sources:" line.

    Args:
        intermediate_steps: List of (AgentAction, observation) tuples from the
            agent executor when return_intermediate_steps=True.

    Returns:
        A string like "\\n\\nSources: source1, source2" or an empty string
        if no sources are found.
    """
    sources = set()
    for _, observation in intermediate_steps:
        # The observation contains blocks like:
        # Source: ...
        # Title: ...
        # URL: ...
        # Content: ...
        for block in observation.split("\n\n"):
            if block.startswith("Source:"):
                source = block.split("\n", 1)[0].replace("Source:", "").strip()
                if source and source != "N/A":
                    sources.add(source)
    if not sources:
        return ""
    return "\n\nSources: " + ", ".join(sorted(sources))


def create_agent(llm, tools):
    """Create a ReAct agent with the given LLM and tools.

    The prompt instructs the model to use the ReAct format: Thought, Action,
    Action Input, Observation, and repeat until a Final Answer is reached.
    The model is asked to cite source names inline, but to leave the
    structured provenance line to the post-processing step.
    """
    prompt = PromptTemplate.from_template(
        """You are an assistant with access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

When providing the final answer, cite the source names from the retrieved
context. For example: "According to [source name], ..." or "Based on
[source name], ...". Do not create a "Sources:" section; the system will
append retrieved source names after your answer.

Begin!

Question: {input}
Thought: {agent_scratchpad}"""
    )
    return create_react_agent(llm, tools, prompt)


def build_agent() -> AgentExecutor:
    """Build an AgentExecutor that runs a ReAct agent with a retriever tool.

    The agent is created via create_agent() and wrapped in an AgentExecutor
    with verbose logging, parsing error handling, and intermediate steps
    enabled for later citation extraction.
    """
    # Use a provider-agnostic chat model. Set OPENAI_API_KEY or configure
    # another provider via init_chat_model.
    llm = init_chat_model("gpt-4o-mini", temperature=0)

    retriever_tool = create_retriever_tool(llm=llm)
    tools = [retriever_tool]

    agent = create_agent(llm, tools)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        return_intermediate_steps=True,  # So we can extract sources later
    )


def run_agentic_rag(agent_executor: AgentExecutor, question: str) -> str:
    """Run a question through an agentic RAG executor and return the answer.

    The question is passed to the AgentExecutor, which runs the ReAct loop
    with the retriever tool. Retrieved source names are appended to the
    final answer as a "Sources:" line.

    Args:
        agent_executor: Configured AgentExecutor with a retriever tool.
        question: The user question to answer.

    Returns:
        The final answer with any retrieved source names appended.
    """
    response = agent_executor.invoke({"input": question})
    answer = response["output"]

    # Append a provenance line with retrieved source names
    sources = format_sources(response.get("intermediate_steps", []))
    if sources:
        answer += sources

    return answer


def main():
    """Run a sample question through the agentic RAG system."""
    print("Building agentic RAG system...")
    agent_executor = build_agent()

    question = "What is RAG and how does it relate to agents?"
    print(f"\nQuestion: {question}\n")
    answer = run_agentic_rag(agent_executor, question)

    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
