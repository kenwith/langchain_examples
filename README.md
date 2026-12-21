# LangChain Examples

A collection of practical, runnable examples for building applications with LangChain. Each example focuses on a specific LangChain concept and is designed to be easy to read, modify, and reuse.

## Table of Contents

- [Overview](#overview)
- [Repository Layout](#repository-layout)
- [Provider Setup](#provider-setup)
- [Quick Start](#quick-start)
- [Examples by Category](#examples-by-category)
  - [Basic](#basic)
  - [RAG](#rag)
  - [Agents](#agents)
  - [LangGraph](#langgraph)
  - [Ollama](#ollama)
- [Example Index](#example-index)
- [Running Examples](#running-examples)
- [Testing](#testing)

## Overview

This repository contains a set of focused examples that demonstrate how to use LangChain for common tasks. The examples are intentionally small and can be run independently. Each example is designed to be executed directly with Python. The examples are grouped into five categories: **Basic**, **RAG**, **Agents**, **LangGraph**, and **Ollama**. This organization helps users quickly locate examples relevant to their use case, whether they are just starting with LangChain or exploring advanced patterns.

## Repository Layout

The repository contains two primary directories:

- `examples/` — Contains the standalone Python scripts that demonstrate LangChain concepts. Each script is self-contained and focuses on a single concept, such as building a prompt template, creating a chain, or implementing a custom tool. The scripts read configuration and credentials from environment variables at runtime. The scripts are stored directly in `examples/` as a flat directory; the category groupings in this README are used to organize the examples by topic.

- `tests/` — Contains the automated test suite for the examples. The tests validate prompt construction, chain execution, output parsing, and other core behaviors. Tests are designed to run without live API calls, using mock-based fixtures to simulate model responses and external services. This keeps the test suite fast, deterministic, and suitable for continuous integration.

The separation between examples and tests keeps the runnable scripts uncluttered while ensuring that each example has corresponding coverage that can be executed in any environment.

## Provider Setup

Most examples require access to a language model provider. The examples read credentials from environment variables and never hard-code API keys. Before running an example, set the appropriate variable for the provider used by that example.

Common provider variables:

- OpenAI: `OPENAI_API_KEY`
- Anthropic: `ANTHROPIC_API_KEY`
- Google: `GOOGLE_API_KEY`
- Hugging Face: `HUGGINGFACEHUB_API_TOKEN`
- Cohere: `COHERE_API_KEY`

For example, in a terminal:

```bash
export OPENAI_API_KEY="<your-key>"
```

The examples use `os.getenv(...)` to read these values at runtime.

### Local Models with Ollama

For local model usage, the examples can be run with Ollama. Ollama provides a simple way to run open-source models locally. The `OLLAMA_HOST` environment variable can be set if needed, and the `ChatOllama` or `Ollama` integration from LangChain is used in the relevant examples. See the [Ollama examples](#ollama) for more details.

## Quick Start

Any example can be run with the following steps:

1. Clone the repository.
2. Install the required dependencies (see `requirements.txt`).
3. Set the appropriate provider environment variables as described above.
4. Run the script with Python from the repository root.

For example:

```bash
python examples/01_prompt_template.py
```

## Examples by Category

The examples are grouped into five categories. Each category focuses on a specific aspect of LangChain usage and includes both introductory and advanced examples.

### Basic

These examples introduce core LangChain concepts, including prompt templates, output parsers, chains, chat models, memory, and asynchronous batch processing. They are ideal for newcomers and as a foundation for the advanced examples in other categories.

- `01_prompt_template.py` — Demonstrates how to create and use a prompt template.
- `02_simple_chain.py` — Shows how to build a basic LLMChain.
- `03_output_parser.py` — Illustrates the use of structured output parsers.
- `04_sequential_chain.py` — Combines multiple chains in sequence.
- `05_chat_model.py` — Demonstrates direct use of a chat model with system and user messages.
- `06_conversation_memory.py` — Adds conversational memory to a chain so it can recall prior messages.
- `07_async_batch.py` — Demonstrates asynchronous batch processing of multiple prompts or model calls.

### RAG

Retrieval-Augmented Generation (RAG) examples show how to combine document retrieval with language models to answer questions based on custom data. The examples cover vector stores, metadata filtering, hybrid search, multi-query expansion, and self-querying retrievers.

- `08_rag_basic.py` — Implements a simple RAG pipeline with a vector store.
- `09_rag_with_metadata.py` — Demonstrates filtering by metadata during retrieval.
- `10_rag_hybrid_search.py` — Combines keyword and vector search for better results.
- `11_rag_multi_query.py` — Generates multiple query variations and retrieves documents for each to improve coverage.
- `12_rag_self_query.py` — Uses a self-querying retriever to infer metadata filters from natural language questions.

### Agents

Agent examples demonstrate how to build autonomous agents that use tools to complete tasks. They cover ReAct reasoning, tool use, conversational memory, OpenAI tool calling, and structured output. Agent-based structured output is demonstrated in `17_agent_structured_output.py`, which shows how an agent can return schema-validated data for reliable programmatic consumption.

- `13_agent_with_tools.py` — Creates an agent that uses a search tool and a calculator.
- `14_agent_with_memory.py` — Adds conversational memory to an agent.
- `15_agent_react.py` — Implements the ReAct pattern for reasoning and acting.
- `16_agent_openai_tools.py` — Builds an agent that uses OpenAI tool calling to select and invoke tools.
- `17_agent_structured_output.py` — Shows how to produce structured, schema-validated output from an agent.

### LangGraph

LangGraph examples explore graph-based workflows for building stateful, multi-step applications. They cover state graphs, conditional transitions, agent loops, tool nodes, and persistent memory.

- `18_graph_basic.py` — Builds a simple state graph with two nodes.
- `19_graph_with_conditional_edges.py` — Uses conditional transitions based on state.
- `20_graph_agent.py` — Combines LangGraph with an agent loop.
- `21_graph_with_tools.py` — Adds a tool-calling node to a graph workflow.
- `22_graph_with_memory.py` — Persists graph state across executions using memory.

### Ollama

These examples focus on using local models via Ollama, enabling offline or privacy-sensitive applications. They cover chat completions, embeddings, RAG, tool calling, structured output, caching, query rewriting, HyDE, contextual compression, asynchronous embeddings, asynchronous query rewriting, asynchronous HyDE, and asynchronous contextual compression.

- `23_ollama_chat.py` — Uses a local model for chat completions.
- `24_ollama_embeddings.py` — Generates embeddings with a local model.
- `25_ollama_rag.py` — Combines Ollama with a vector store for RAG.
- `26_ollama_tools.py` — Uses a local Ollama model with tool calling.
- `27_ollama_structured_output.py` — Generates structured output with a local model.
- `28_ollama_llm_caching.py` — Demonstrates caching of LLM responses to reduce repeated calls.
- `29_async_ollama_embeddings.py` — Generates embeddings asynchronously with a local Ollama model.
- `30_async_ollama_query_rewriting.py` — Rewrites queries asynchronously with a local Ollama model.
- `31_async_ollama_hyde.py` — Generates hypothetical document embeddings asynchronously with a local Ollama model to improve retrieval.
- `32_async_ollama_contextual_compression.py` — Compresses retrieved documents asynchronously with a local Ollama model to focus on relevant content.
- `33_async_ollama_llm_caching.py` — Demonstrates asynchronous caching of LLM responses with a local Ollama model.
- `34_ollama_query_rewriting.py` — Rewrites queries with a local Ollama model to improve retrieval.
- `35_ollama_hyde.py` — Generates hypothetical document embeddings with a local Ollama model to improve retrieval.
- `36_ollama_contextual_compression.py` — Compresses retrieved documents with a local Ollama model to focus on relevant content.
- `37_ollama_llm_caching.py` — Demonstrates caching of LLM responses to reduce repeated calls.

## Example Index

The following table lists every script in `examples/` with a short description. The category column refers to the groupings in the previous section. This table is maintained manually and should be updated whenever new examples are added or removed.

| Script | Category | Description |
| --- | --- | --- |
| `01_prompt_template.py` | Basic | Demonstrates how to create and use a prompt template. |
| `02_simple_chain.py` | Basic | Shows how to build a basic LLMChain. |
| `03_output_parser.py` | Basic | Illustrates the use of structured output parsers. |
| `04_sequential_chain.py` | Basic | Combines multiple chains in sequence. |
| `05_chat_model.py` | Basic | Demonstrates direct use of a chat model with system and user messages. |
| `06_conversation_memory.py` | Basic | Adds conversational memory to a chain so it can recall prior messages. |
| `07_async_batch.py` | Basic | Demonstrates asynchronous batch processing of multiple prompts or model calls. |
| `08_rag_basic.py` | RAG | Implements a simple RAG pipeline with a vector store. |
| `09_rag_with_metadata.py` | RAG | Demonstrates filtering by metadata during retrieval. |
| `10_rag_hybrid_search.py` | RAG | Combines keyword and vector search for better results. |
| `11_rag_multi_query.py` | RAG | Generates multiple query variations and retrieves documents for each to improve coverage. |
| `12_rag_self_query.py` | RAG | Uses a self-querying retriever to infer metadata filters from natural language questions. |
| `13_agent_with_tools.py` | Agents | Creates an agent that uses a search tool and a calculator. |
| `14_agent_with_memory.py` | Agents | Adds conversational memory to an agent. |
| `15_agent_react.py` | Agents | Implements the ReAct pattern for reasoning and acting. |
| `16_agent_openai_tools.py` | Agents | Builds an agent that uses OpenAI tool calling to select and invoke tools. |
| `17_agent_structured_output.py` | Agents | Shows how to produce structured, schema-validated output from an agent. |
| `18_graph_basic.py` | LangGraph | Builds a simple state graph with two nodes. |
| `19_graph_with_conditional_edges.py` | LangGraph | Uses conditional transitions based on state. |
| `20_graph_agent.py` | LangGraph | Combines LangGraph with an agent loop. |
| `21_graph_with_tools.py` | LangGraph | Adds a tool-calling node to a graph workflow. |
| `22_graph_with_memory.py` | LangGraph | Persists graph state across executions using memory. |
| `23_ollama_chat.py` | Ollama | Uses a local model for chat completions. |
| `24_ollama_embeddings.py` | Ollama | Generates embeddings with a local model. |
| `25_ollama_rag.py` | Ollama | Combines Ollama with a vector store for RAG. |
| `26_ollama_tools.py` | Ollama | Uses a local Ollama model with tool calling. |
| `27_ollama_structured_output.py` | Ollama | Generates structured output with a local model. |
| `28_ollama_llm_caching.py` | Ollama | Demonstrates caching of LLM responses to reduce repeated calls. |
| `29_async_ollama_embeddings.py` | Ollama | Generates embeddings asynchronously with a local Ollama model. |
| `30_async_ollama_query_rewriting.py` | Ollama | Rewrites queries asynchronously with a local Ollama model. |
| `31_async_ollama_hyde.py` | Ollama | Generates hypothetical document embeddings asynchronously with a local Ollama model to improve retrieval. |
| `32_async_ollama_contextual_compression.py` | Ollama | Compresses retrieved documents asynchronously with a local Ollama model to focus on relevant content. |
| `33_async_ollama_llm_caching.py` | Ollama | Demonstrates asynchronous caching of LLM responses with a local Ollama model. |
| `34_ollama_query_rewriting.py` | Ollama | Rewrites queries with a local Ollama model to improve retrieval. |
| `35_ollama_hyde.py` | Ollama | Generates hypothetical document embeddings with a local Ollama model to improve retrieval. |
| `36_ollama_contextual_compression.py` | Ollama | Compresses retrieved documents with a local Ollama model to focus on relevant content. |
| `37_ollama_llm_caching.py` | Ollama | Demonstrates caching of LLM responses to reduce repeated calls. |

## Running Examples

Each example is a standalone Python script that can be executed directly. Ensure that the required dependencies are installed (see `requirements.txt`) and that the appropriate environment variables are set for the provider used by the example. For Ollama examples, ensure that Ollama is installed and running locally, and that the desired model is pulled (e.g., `ollama pull llama3`).

To run an example, use the following command from the repository root:

```bash
python examples/<script_name>.py
```

For example:

```bash
python examples/23_ollama_chat.py
```

## Testing

The repository includes a test suite in the `tests/` directory. The tests are designed to run without live API calls, using mock-based fixtures to simulate model responses and external services. To run the tests, use:

```bash
pytest
```

The test suite validates prompt construction, chain execution, output parsing, and other core behaviors. Tests are organized to mirror the examples and can be run individually or as a group.
