# LangChain Examples

A collection of practical, runnable examples for building applications with LangChain. Each example focuses on a specific LangChain concept and is designed to be easy to read, modify, and reuse.

## Table of Contents

- [Overview](#overview)
- [Repository Layout](#repository-layout)
- [Provider Setup](#provider-setup)
- [Quick Start](#quick-start)
- [Examples by Category](#examples-by-category)
- [Running Examples](#running-examples)
- [Testing](#testing)

## Overview

This repository contains a set of focused examples that demonstrate how to use LangChain for common tasks. The examples are intentionally small and can be run independently. Each example is designed to be executed directly with Python.

## Repository Layout

The repository is organized into two main directories:

- `examples/` — Contains the standalone Python scripts that demonstrate LangChain concepts. Each script is self-contained and focuses on a single concept, such as building a prompt template, creating a chain, or implementing a custom tool. The scripts read configuration and credentials from environment variables at runtime.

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

For local model usage, the examples can be configured to use Ollama. Ollama provides a local server that exposes an OpenAI-compatible API. To use Ollama, set the following environment variables:

- `OLLAMA_BASE_URL` — The base URL of the Ollama server (e.g., `http://localhost:11434`)
- `OLLAMA_MODEL` — The name of the model to use (e.g., `llama3`)

These variables are read by the examples that support local models. When set, the examples will connect to the specified Ollama instance instead of a cloud provider.

Note that not all examples may support Ollama; the examples that do will check for these variables. If both cloud provider keys and Ollama variables are set, the cloud provider takes precedence unless the example explicitly prioritizes local models.

To set these variables, a terminal example:

```bash
export OLLAMA_BASE_URL="http://localhost:11434"
export OLLAMA_MODEL="llama3"
```

## Quick Start

Install the required packages:

```bash
pip install -r requirements.txt
```

Run an example:

```bash
python <example-file>.py
```

See the [Examples by Category](#examples-by-category) section for a list of available examples.

## Examples by Category

The examples are grouped by the LangChain concept they illustrate. The categories below describe the types of examples available in the repository.

### Models

- Call a language model directly
- Use chat models with system, human, and AI messages
- Stream model responses

### Prompts

- Build reusable prompt templates
- Use few-shot examples
- Create chat prompt templates

### Chains

- Combine a prompt and a model into an `LLMChain`
- Run multiple steps in sequence
- Transform output between chain steps

### Memory

- Keep conversation history in a buffer
- Summarize past messages
- Use vector-store-backed memory for longer conversations

### Retrieval and RAG

- Load documents from text, PDF, and web sources
- Split documents into chunks
- Generate embeddings and store them in a vector store
- Retrieve relevant context and answer questions
- Create an async custom retriever for non-blocking retrieval
- Use async retrieval QA to answer questions asynchronously

### Agents

- Create a tool-using agent
- Implement ReAct reasoning and acting
- Use plan-and-execute agents

### Tools

- Define custom tools
- Create an async custom tool for non-blocking execution
- Combine tools into a toolkit
- Connect to external tools and APIs

### Output Parsers

- Parse comma-separated model output
- Parse structured JSON-like output
- Automatically fix malformed output
- Implement a custom output parser for domain-specific formats

### Callbacks and Streaming

- Listen to LangChain events with a custom callback
- Stream tokens to the console as they are generated

## Running Examples

All examples are standalone Python scripts. To run one:

```bash
python <example-file>.py
```

Install dependencies first if needed:

```bash
pip install -r requirements.txt
```

Set the provider environment variable before running. The examples read credentials from `os.getenv(...)`, so no API key should be placed in source code.

## Testing

The repository includes a mock-based test suite to verify that the examples are functional and that the code behaves as expected. The tests are designed to run without requiring live API calls, using mocked or stubbed responses to simulate model outputs and external dependencies. This allows the tests to be executed in a continuous integration environment without external credentials or network access.

To run the test suite:

```bash
pytest
```

The tests are located in the `tests/` directory and cover the core functionality of each example, including prompt construction, chain execution, and output parsing. Running the tests is recommended before contributing changes to ensure that existing examples are not broken.
