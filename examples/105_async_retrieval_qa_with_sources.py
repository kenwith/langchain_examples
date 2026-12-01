"""Async example that returns source documents alongside the answer and prints them clearly."""

import asyncio
import os

from langchain.chains import RetrievalQAWithSourcesChain
from langchain.chat_models import init_chat_model
from langchain.docstore.document import Document
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS


def create_retriever() -> FAISS:
    """Create a vector store retriever from sample documents."""
    # Sample documents about the history of artificial intelligence
    sample_texts = [
        "Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans and animals.",
        "The term 'artificial intelligence' was first coined by John McCarthy in 1956 at the Dartmouth Conference.",
        "Early AI research in the 1950s focused on problem solving and symbolic methods.",
        "In the 1980s, expert systems became widely used in industry, encoding human expertise in rule-based systems.",
        "Machine learning, a subset of AI, involves algorithms that improve through experience, often using neural networks.",
        "Deep learning, a modern machine learning technique, uses multi-layered neural networks to model complex patterns.",
        "Modern AI applications include natural language processing, computer vision, and autonomous vehicles.",
        "The development of large language models (LLMs) in the 2020s has revolutionized natural language understanding and generation.",
    ]

    documents = [Document(page_content=text) for text in sample_texts]

    # Split text into chunks (though already small, for demonstration)
    text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=0)
    docs = text_splitter.split_documents(documents)

    # Create embeddings and vector store
    embeddings = OpenAIEmbeddings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "your-openai-api-key-placeholder")
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore.as_retriever()


async def run_async_qa_with_sources(question: str) -> dict:
    """Run async retrieval QA with sources and return the result."""
    # Initialize a chat model (provider-agnostic)
    chat_model = init_chat_model(
        model="gpt-3.5-turbo",
        api_key=os.getenv("OPENAI_API_KEY", "your-openai-api-key-placeholder"),
    )

    # Create retriever
    retriever = create_retriever()

    # Build the QA chain with sources
    chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=chat_model,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    # Invoke asynchronously
    result = await chain.ainvoke({"question": question})
    return result


async def main() -> None:
    """Main async demo."""
    question = "What is deep learning and how does it relate to AI?"
    print(f"Question: {question}\n")

    result = await run_async_qa_with_sources(question)

    print("Answer:")
    print(result["answer"])
    print("\nSources:")
    for i, source in enumerate(result["source_documents"], 1):
        print(f"{i}. {source.page_content}")
        print(f"   (metadata: {source.metadata})")


if __name__ == "__main__":
    asyncio.run(main())
