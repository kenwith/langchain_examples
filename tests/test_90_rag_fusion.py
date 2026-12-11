"""Unit tests for reciprocal_rank_fusion using sample documents.

This module contains plain functions that verify the behavior of the
reciprocal_rank_fusion utility from langchain.retrievers.ensemble.
"""

from langchain_core.documents import Document
from langchain.retrievers.ensemble import reciprocal_rank_fusion

# Sample documents used across tests
DOC_A = Document(page_content="The quick brown fox jumps over the lazy dog", metadata={"id": 1})
DOC_B = Document(page_content="A fast brown fox leaps over a sleepy dog", metadata={"id": 2})
DOC_C = Document(page_content="The lazy dog sleeps all day", metadata={"id": 3})
DOC_D = Document(page_content="Foxes are wild animals", metadata={"id": 4})

# README-style table of tests
# | Test Name | Description |
# |-----------|-------------|
# | test_reciprocal_rank_fusion_basic | Fuses two ranked lists and verifies ordering and content. |
# | test_reciprocal_rank_fusion_empty | Returns an empty list when input is empty. |
# | test_reciprocal_rank_fusion_single_list | Returns the same list when only one ranked list is provided. |
# | test_reciprocal_rank_fusion_ranking_by_score | Verifies the exact ranking order produced by reciprocal rank fusion scores. |
# | test_reciprocal_rank_fusion_tie_breaking | Verifies deterministic tie-breaking when scores are equal, preserving first-appearance order. |
# | test_reciprocal_rank_fusion_tie_breaking_reverse | Verifies tie-breaking respects the first-appearance order when input order is reversed. |

def test_reciprocal_rank_fusion_basic():
    """Fuses two ranked lists and verifies ordering and content."""
    list1 = [DOC_A, DOC_B, DOC_C]
    list2 = [DOC_B, DOC_C, DOC_D]
    fused = reciprocal_rank_fusion([list1, list2])
    # DOC_B appears in both lists, so it should be first
    assert fused[0].page_content == DOC_B.page_content
    # DOC_C appears in both lists, so it should be second
    assert fused[1].page_content == DOC_C.page_content
    # DOC_A appears only in list1, DOC_D only in list2; both should be present
    contents = {doc.page_content for doc in fused}
    assert DOC_A.page_content in contents
    assert DOC_D.page_content in contents

def test_reciprocal_rank_fusion_empty():
    """Returns an empty list when input is empty."""
    assert reciprocal_rank_fusion([]) == []

def test_reciprocal_rank_fusion_single_list():
    """Returns the same list when only one ranked list is provided."""
    single = [DOC_A, DOC_B, DOC_C]
    fused = reciprocal_rank_fusion([single])
    assert fused == single

def test_reciprocal_rank_fusion_ranking_by_score():
    """Verifies the exact ranking order produced by reciprocal rank fusion scores."""
    list1 = [DOC_A, DOC_B, DOC_C]
    list2 = [DOC_B, DOC_C, DOC_D]
    fused = reciprocal_rank_fusion([list1, list2])
    # Expected scores (k=60):
    # DOC_A: 1/60
    # DOC_B: 1/61 + 1/60
    # DOC_C: 1/62 + 1/61
    # DOC_D: 1/62
    # Order should be DOC_B, DOC_C, DOC_A, DOC_D.
    assert [doc.page_content for doc in fused] == [
        DOC_B.page_content,
        DOC_C.page_content,
        DOC_A.page_content,
        DOC_D.page_content,
    ]

def test_reciprocal_rank_fusion_tie_breaking():
    """Verifies deterministic tie-breaking when scores are equal, preserving first-appearance order."""
    list1 = [DOC_A, DOC_B]
    list2 = [DOC_B, DOC_A]
    fused = reciprocal_rank_fusion([list1, list2])
    # Both documents have identical scores; the first appearance in list1 determines order.
    assert fused[0].page_content == DOC_A.page_content
    assert fused[1].page_content == DOC_B.page_content

def test_reciprocal_rank_fusion_tie_breaking_reverse():
    """Verifies tie-breaking respects the first-appearance order when input order is reversed."""
    list1 = [DOC_B, DOC_A]
    list2 = [DOC_A, DOC_B]
    fused = reciprocal_rank_fusion([list1, list2])
    # Scores are still identical, but DOC_B appears first in list1.
    assert fused[0].page_content == DOC_B.page_content
    assert fused[1].page_content == DOC_A.page_content

if __name__ == "__main__":
    # Small demo of reciprocal_rank_fusion with sample documents.
    # Optionally uses init_chat_model to generate a response if an API key is present.
    import os

    print("Running reciprocal_rank_fusion demo...")
    list1 = [DOC_A, DOC_B, DOC_C]
    list2 = [DOC_B, DOC_C, DOC_D]
    fused = reciprocal_rank_fusion([list1, list2])
    print("Fused documents:")
    for doc in fused:
        print(f"  {doc.page_content}")

    # Optional chat model usage (provider-agnostic via init_chat_model)
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        from langchain.chat_models import init_chat_model
        model = init_chat_model("gpt-4o-mini", api_key=api_key)
        prompt = "Summarize the following documents:\n\n" + "\n".join(doc.page_content for doc in fused)
        response = model.invoke(prompt)
        print("\nChat model response:")
        print(response.content)
    else:
        print("\nNo OPENAI_API_KEY set; skipping chat model demo.")
