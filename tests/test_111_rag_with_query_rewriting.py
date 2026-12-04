"""Tests for RAG with query rewriting chain."""

from unittest.mock import MagicMock, patch

from langchain.chat_models import init_chat_model
from langchain.schema import Document

def create_rag_chain(llm, retriever):
    """Create a RAG chain that rewrites the query before retrieval."""
    def chain(question: str) -> str:
        # Rewrite the query for better retrieval
        rewritten_query = llm.invoke(f"Rewrite for retrieval: {question}")
        # Retrieve relevant documents
        docs = retriever.invoke(rewritten_query)
        # Generate answer using the rewritten query and documents
        answer = llm.invoke(f"Question: {question}\nContext: {docs}\nAnswer:")
        return answer
    return chain

def test_query_rewriting_uses_rewritten_query_for_retrieval():
    """Test that the retriever is called with the rewritten query."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = ["rewritten query", "final answer"]
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content="doc1")]

    chain = create_rag_chain(mock_llm, mock_retriever)
    result = chain("original question")

    # Verify the retriever was called with the rewritten query
    mock_retriever.invoke.assert_called_once_with("rewritten query")
    # Verify the LLM was called twice (once for rewriting, once for answer)
    assert mock_llm.invoke.call_count == 2
    # Verify the final answer
    assert result == "final answer"

def test_query_rewriting_chain_handles_empty_documents():
    """Test that the chain works even when no documents are retrieved."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = ["rewritten query", "I don't know."]
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = []

    chain = create_rag_chain(mock_llm, mock_retriever)
    result = chain("question")

    assert result == "I don't know."
    mock_retriever.invoke.assert_called_once_with("rewritten query")

def test_init_chat_model_usage():
    """Test that init_chat_model can be used to create a chat model."""
    # This test demonstrates provider-agnostic model initialization.
    with patch("langchain.chat_models.init_chat_model") as mock_init:
        mock_init.return_value = MagicMock()
        llm = init_chat_model(model="gpt-4", temperature=0)
        mock_init.assert_called_once_with(model="gpt-4", temperature=0)
        assert llm is not None

if __name__ == "__main__":
    # Simple demonstration of the chain with mocked components.
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = ["What is the capital of France?", "Paris is the capital of France."]
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content="France's capital is Paris.")]

    chain = create_rag_chain(mock_llm, mock_retriever)
    print(chain("What is the capital of France?"))
