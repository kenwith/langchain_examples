"""Basic chains example.

This module demonstrates how to create and run basic LangChain chains.
It includes examples of LLMChain, SimpleSequentialChain, and SequentialChain.
"""

from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SimpleSequentialChain, SequentialChain


def run() -> None:
    """Run the basic chain examples."""
    llm = OpenAI(temperature=0.9)

    # Example 1: LLMChain
    print("Example 1: LLMChain")
    prompt = PromptTemplate(
        input_variables=["product"],
        template="What is a good name for a company that makes {product}?",
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    print(chain.run("colorful socks"))
    print()

    # Example 2: SimpleSequentialChain
    print("Example 2: SimpleSequentialChain")
    first_prompt = PromptTemplate(
        input_variables=["product"],
        template="What is a good name for a company that makes {product}?",
    )
    first_chain = LLMChain(llm=llm, prompt=first_prompt)

    second_prompt = PromptTemplate(
        input_variables=["company_name"],
        template="Write a catchphrase for the following company: {company_name}",
    )
    second_chain = LLMChain(llm=llm, prompt=second_prompt)

    sequential_chain = SimpleSequentialChain(chains=[first_chain, second_chain], verbose=True)
    print(sequential_chain.run("colorful socks"))
    print()

    # Example 3: SequentialChain
    print("Example 3: SequentialChain")
    prompt_1 = PromptTemplate(
        input_variables=["input"],
        template="Translate the following sentence to French: {input}",
    )
    chain_1 = LLMChain(llm=llm, prompt=prompt_1, output_key="french_text")

    prompt_2 = PromptTemplate(
        input_variables=["french_text"],
        template="Translate the following French sentence to English: {french_text}",
    )
    chain_2 = LLMChain(llm=llm, prompt=prompt_2, output_key="english_text")

    overall_chain = SequentialChain(
        chains=[chain_1, chain_2],
        input_variables=["input"],
        output_variables=["english_text"],
        verbose=True,
    )
    print(overall_chain.run("Hello world"))


if __name__ == "__main__":
    run()
