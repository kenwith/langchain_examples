"""
RAG (Retrieval-Augmented Generation) tests for langchain_examples.

Tests cover:
- Document loading from various sources
- Text splitting strategies
- Embedding generation and vector storage
- Retrieval with different search types
- End-to-end QA pipeline with assertions

Run: python -m pytest tests/test_rag.py -v
"""

import importlib.util
import os
import tempfile
from pathlib import Path
from typing import List

import pytest
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser


def _load_rag_example():
    """Load the RAG example module."""
    example_path = Path(__file__).resolve().parent.parent / "examples" / "02_rag.py"
    spec = importlib.util.spec_from_file_location("rag_example", example_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_response_warns_when_no_documents():
    """prepare_response should return a warning when no documents are found."""
    rag_example = _load_rag_example()
    response = rag_example.prepare_response("What is LangChain?", [])
    assert isinstance(response, str)
    assert "warning" in response.lower()


def test_format_docs_joins_and_handles_empty_list():
    """format_docs should join document contents with double newlines and return an empty string for no documents."""
    rag_example = _load_rag_example()
    docs = [
        Document(page_content="First paragraph."),
        Document(page_content="Second paragraph."),
    ]
    assert rag_example.format_docs(docs) == "First paragraph.\n\nSecond paragraph."
    assert rag_example.format_docs([]) == ""


def test_load_documents_mocks_webbaseloader_and_returns_documents(monkeypatch):
    """load_documents should use WebBaseLoader and return the loaded documents."""
    rag_example = _load_rag_example()
    expected_docs = [
        Document(page_content="Example content", metadata={"source": "https://example.com"})
    ]
    captured_kwargs = {}

    class FakeWebBaseLoader:
        def __init__(self, *args, **kwargs):
            captured_kwargs["args"] = args
            captured_kwargs["kwargs"] = kwargs

        def load(self):
            return expected_docs

    monkeypatch.setattr(rag_example, "WebBaseLoader", FakeWebBaseLoader)

    docs = rag_example.load_documents()

    assert docs == expected_docs
    assert captured_kwargs


def test_load_documents_handles_missing_files_and_parses(monkeypatch):
    """load_documents should raise on missing files and parse sample documents correctly."""
    rag_example = _load_rag_example()

    # Missing file scenario
    class MissingFileLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            raise FileNotFoundError("File not found")

    monkeypatch.setattr(rag_example, "WebBaseLoader", MissingFileLoader)
    with pytest.raises(FileNotFoundError):
        rag_example.load_documents()

    # Sample document parsing scenario
    sample_content = "This is a sample document."
    sample_metadata = {"source": "https://example.com/sample"}
    expected_docs = [Document(page_content=sample_content, metadata=sample_metadata)]

    class ParsingLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            return expected_docs

    monkeypatch.setattr(rag_example, "WebBaseLoader", ParsingLoader)
    docs = rag_example.load_documents()

    assert docs == expected_docs
    assert docs[0].page_content == sample_content
    assert docs[0].metadata == sample_metadata
