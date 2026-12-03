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

For local model usage, the examples can
