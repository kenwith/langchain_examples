"""
Example: Custom Output Parser for Comma-Separated Lists
"""

import os
import re

from langchain_core.output_parsers import BaseOutputParser
from langchain_chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate


class CommaSeparatedListOutputParser(BaseOutputParser[list[str]]):
    """
    Custom output parser that converts a comma-separated string into a list.

    The parser validates the parsed data and raises informative exceptions
    when the output does not conform to expected formats.
    """

    def parse(self, text: str) -> list[str]:
        """
        Parse the text into a list of items separated by commas.

        If the text is not a comma-separated list, retries once with alternate
        delimiters before raising a clear error.
        """
        return self.parse_with_retry(text)

    def parse_with_retry(self, text: str) -> list[str]:
        """
        Parse the text, retrying once on malformed output.

        The first attempt expects a comma-separated list. If that fails, a
        second attempt is made using semicolons or newlines as delimiters.
        """
        try:
            return self._parse_comma_separated(text)
        except ValueError:
            # Retry once with alternate delimiters
            items = [item.strip() for item in re.split(r"[\n;]", text) if item.strip()]
            if items:
                return self._validate_items(items, original_text=text)
            raise ValueError(
                f"Failed to parse output as a list: {text!r}. "
                "Expected a comma-separated list, or a list separated by "
                "semicolons or newlines, but no valid items were found."
            ) from None

    def _parse_comma_separated(self, text: str) -> list[str]:
        """
        Parse a comma-separated string into a list of non-empty items.

        Raises ValueError with specific diagnostics if the text is not a
        valid comma-separated list.
        """
        if not text or not text.strip():
            raise ValueError("Output is empty or contains only whitespace")
        if "," not in text:
            raise ValueError(
                f"Output is not a comma-separated list: {text!r}. "
                "Expected at least one comma to separate items."
            )
        items = [item.strip() for item in text.split(",")]
        items = [item for item in items if item]
        if not items:
            raise ValueError(
                f"Output contains no non-empty items after splitting on commas: {text!r}"
            )
        return self._validate_items(items, original_text=text)

    def _validate_items(self, items: list[str], original_text: str) -> list[str]:
        """
        Validate the parsed list items.

        Ensures each item is a non-empty string and the list is not empty.
        Raises ValueError with a descriptive message if validation fails.
        """
        if not items:
            raise ValueError(
                f"Parsed list is empty for input: {original_text!r}"
            )
        for i, item in enumerate(items):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Invalid item at index {i} in parsed list: {item!r}. "
                    f"Input text was: {original_text!r}"
                )
        return items


def run_example() -> None:
    """
    Demonstrate the custom output parser with a chat model.
    """
    # Initialize a chat model (provider-agnostic)
    model = init_chat_model(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),  # Placeholder only
    )

    # Create a prompt that asks for a comma-separated list
    prompt = PromptTemplate.from_template(
        "List three fruits as a comma-separated list (no extra text):"
    )

    # Chain the prompt, model, and parser
    chain = prompt | model | CommaSeparatedListOutputParser()

    # Invoke the chain
    result = chain.invoke({})
    print("Parsed list:", result)


if __name__ == "__main__":
    run_example()
